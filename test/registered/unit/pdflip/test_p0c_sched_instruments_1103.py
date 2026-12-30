"""P0C scheduler instruments (03.11.): D-DECODE-GAP ``result_host`` (htsglang dc1d31ad4c / c6320c7665) and the LOOP-ITER-SLOW stack sampler
(htsglang 3483b02223 S2 + 9c50d482a9 SOLL-3), live on the Form B host.

THE BLIND SPOT (boot A): the effective decode round went 31 -> 211 ms while DSTEP wall stayed at 23
ms -- the time BETWEEN the rounds, in the scheduler thread (a publish loop), stood in no instrument. D-DECODE-GAP existed in the code but was OFF on the
Form B host (``_formhp()`` gate of formhp-legacy-1026), so a port of its cause alone would have been dead code there. P0C ports the cause AND opens
the gate (``FLLIPER_FORMHP_DECODE_GAP``, default ON); the stack sampler names the call inside a sched span that ran >= 2 s.

Both are instruments: nothing here may change a decision. The mutants name the danger directions (an instrument that touches the batch or the
scheduler, one that raises into the pass, a sampler that dumps every thread or too late).
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.managers.scheduler_components import loop_iter_slow as LIS
from flliper.srt.pdflip import d_decode_gap as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# ------------------------------------------------------------------------------------------------ result_host (htsglang test, verbatim cases)
def _gap(result_ms, ext=None, end=34.0):
    tr = G.Tracker(400, 0, 0.0)
    tr.on_batch(0.0, 3, 0, 1)
    tr.on_run_end(0.06, 3)
    if ext is not None:
        t0, t1, tok = ext
        tr.on_batch(t0, 0, tok, 1)  # a pure extend opens its window ...
        tr._close_extend(t1)  # ... and closes at t1
    tr.span("result", result_ms)
    tr.span("recv", 20.0)
    return tr.on_batch(end, 3, 0, 1)


def test_the_metal_case_with_a_short_extend_is_result_host_not_d_prefill():
    rec = _gap(33182.0, ext=(0.2, 0.567, 196), end=33.7)
    assert rec["d_prefill_ms"] < 0.5 * rec["gap_ms"]
    assert rec["cause"] == "result_host", rec["cause"]


def test_without_an_extend_it_is_result_host_not_other():
    assert _gap(27890.0, end=28.0)["cause"] == "result_host"


def test_a_small_result_span_keeps_the_old_causes():
    assert _gap(50.0, end=1.0)["cause"] == "other"
    assert _gap(50.0, ext=(0.2, 0.5, 196), end=1.0)["cause"] == "d_prefill"


def test_a_long_extend_stays_d_prefill():
    assert _gap(3000.0, ext=(0.2, 7.2, 2048), end=10.0)["cause"] == "d_prefill"


def test_the_census_counts_the_new_cause():
    tr = G.Tracker(400, 0, 0.0)
    tr.on_batch(0.0, 3, 0, 1)
    tr.span("result", 9000.0)
    tr.on_batch(10.0, 3, 0, 1)
    assert tr.census["result_host"][0] == 1


def test_a_finished_request_batch_of_boot_a_is_named_result_host():
    """Boot A: ``S108 TURN-END-L2`` 142 ms on average, up to 480 ms, in process_batch_result -- a gap those 480 ms fill is named, not ``other``."""
    assert _gap(480.0, end=0.6)["cause"] == "result_host"


def test_mutant_result_cause_dropped_leaves_other(monkeypatch):
    """MUTANT (danger direction: the blind spot stays blind): the cause list without result_host names the metal gap ``other`` again."""
    monkeypatch.setattr(G.Tracker, "_record", _record_without_result_host)
    with pytest.raises(AssertionError):
        test_without_an_extend_it_is_result_host_not_other()


def _record_without_result_host(self, gap_ms, flip, idle=False):
    self.spans = {k: v for k, v in self.spans.items() if k != "result"}
    return _orig_record(self, gap_ms, flip, idle=idle)


_orig_record = G.Tracker._record


# ------------------------------------------------------------------------------------------------ the Form B gate
class _Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode


class _Batch:
    def __init__(self, decode=True, rows=3, rids=("a", "b", "c"), extend_tokens=0):
        self.forward_mode = _Mode(decode)
        self.reqs = [types.SimpleNamespace(rid=r) for r in rids]
        self.decoding_reqs = []
        self.extend_num_tokens = extend_tokens
        self._rows = rows

    def batch_size(self):
        return self._rows


def _sched(rank=0):
    return types.SimpleNamespace(tp_rank=rank)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP", "FLLIPER_PDFLIP_GROUP", G.ENV, G.ENV_FORMB):
        monkeypatch.delenv(k, raising=False)
    G._SAID.clear()
    yield
    G._SAID.clear()


def _msgs(caplog, mark="D-DECODE-GAP"):
    return [r.getMessage() for r in caplog.records if mark in r.getMessage()]


def test_form_b_host_runs_the_tracker_and_says_so_with_its_inputs(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    with caplog.at_level(logging.INFO):
        tr = G.tracker(_sched())
        G.tracker(_sched())  # a second scheduler object: no second line
    assert tr is not None and tr.quiet_max == G.FORMB_QUIET_MAX
    on = [m for m in _msgs(caplog) if " ON " in m]
    assert len(on) == 1, on
    for field in ("form=B", "rank0=1", "bound_ms=400", "census_s=300", "formhp=1", "group_d=0"):
        assert field in on[0], (field, on[0])


def test_the_form_b_switch_off_is_the_form_before_with_a_reason(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(G.ENV_FORMB, "0")
    with caplog.at_level(logging.INFO):
        assert G.tracker(_sched()) is None
    assert any("BLOCKED reason=form_b_switch_off" in m for m in _msgs(caplog))


def test_a_peer_rank_and_the_main_switch_are_named(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    with caplog.at_level(logging.INFO):
        assert G.tracker(_sched(rank=1)) is None
    assert any("BLOCKED reason=not_log_rank" in m for m in _msgs(caplog))
    G._SAID.clear()
    caplog.clear()
    monkeypatch.setenv(G.ENV, "0")
    with caplog.at_level(logging.INFO):
        assert G.tracker(_sched()) is None
    assert any("BLOCKED reason=switch_off" in m for m in _msgs(caplog))


def test_neither_group_d_nor_form_b_stays_off_with_a_reason(caplog):
    with caplog.at_level(logging.INFO):
        assert G.tracker(_sched()) is None
    assert any("BLOCKED reason=not_group_d_and_not_form_b" in m for m in _msgs(caplog))


def test_group_d_classic_is_unchanged(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    tr = G.tracker(_sched())
    assert tr is not None and tr.quiet_max is None, "classic D prints every gap as before"


def test_form_b_gap_line_through_the_run_funnel_names_result_host(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    s = _sched()
    t = {"now": 100.0}
    with caplog.at_level(logging.INFO):
        G.on_batch(s, _Batch(), now=t["now"])
        G.on_run_end(s, _Batch(), now=t["now"] + 0.02)
        tr = G.tracker(s)
        tr.span("result", 900.0)
        G.on_batch(s, _Batch(), now=t["now"] + 1.0)
    gap = [m for m in _msgs(caplog) if " gap_ms=" in m]
    assert len(gap) == 1 and "cause=result_host" in gap[0] and "result:900" in gap[0], gap


def test_form_b_explained_pauses_are_quota_limited_and_the_host_causes_never(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    s = _sched()
    now = 100.0
    with caplog.at_level(logging.INFO):
        G.on_batch(s, _Batch(), now=now)
        for i in range(12):  # 12 prefill chunks between two decode rounds each: d_prefill pauses of 600 ms
            G.on_batch(s, _Batch(decode=False, rows=0, rids=(), extend_tokens=2048), now=now + 0.05)
            G.on_batch(s, _Batch(), now=now + 0.65)
            now += 0.65
        G.tracker(s).span("result", 700.0)
        G.on_batch(s, _Batch(), now=now + 0.75)
    gaps = [m for m in _msgs(caplog) if " gap_ms=" in m]
    assert sum("cause=d_prefill" in m for m in gaps) == G.FORMB_QUIET_MAX, "the quota of explained pauses"
    assert sum("cause=result_host" in m for m in gaps) == 1, "a host cause always prints"
    assert G.tracker(s).census["d_prefill"][0] == 12, "all of them stay in the census"


# ------------------------------------------------------------------------------------------------ decision-free
def _snapshot(o):
    return {k: copy.copy(v) for k, v in vars(o).items() if k != G._ATTR}


def test_the_instrument_changes_nothing_it_reads(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    s, b = _sched(), _Batch()
    before_s, before_b = _snapshot(s), vars(b).copy()
    r = [G.on_batch(s, b, now=1.0), G.on_run_end(s, b, now=1.1), G.span(s, "result", time.perf_counter()),
         G.note(s, "seat"), G.on_batch(s, b, now=2.0)]
    assert r == [None] * 5, "an instrument returns nothing: no decision can depend on it"
    assert _snapshot(s) == before_s and vars(b) == before_b
    assert set(vars(s)) == set(before_s) | {G._ATTR}


def test_mutant_an_instrument_that_touches_the_batch_is_caught(monkeypatch):
    """MUTANT (danger direction: an instrument changes a decision input): ``_batch_rids`` marks the batch."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    orig = G._batch_rids

    def touching(batch):
        batch.marked = True
        return orig(batch)

    monkeypatch.setattr(G, "_batch_rids", touching)
    with pytest.raises(AssertionError):
        test_the_instrument_changes_nothing_it_reads(monkeypatch)


def _never_raises(funnel):
    s = _sched()
    funnel(s, object(), 1.0)
    funnel(s, None, 2.0)


def test_a_broken_batch_never_raises_into_the_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _never_raises(lambda s, b, now: G.on_batch(s, b, now=now))
    _never_raises(lambda s, b, now: G.on_run_end(s, b, now=now))
    G.span(_sched(), "result", "not-a-time")


def test_mutant_a_funnel_without_its_guard_raises_into_the_pass(monkeypatch):
    """MUTANT (danger direction: the instrument kills the scheduler round): the funnel's body without its try/except."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")

    def unguarded(s, b, now):
        G.tracker(s).on_batch(now, b, 0, None)  # the tracker fed straight from the batch object, no guard, no _batch_terms

    with pytest.raises(TypeError):
        _never_raises(unguarded)


# ------------------------------------------------------------------------------------------------ the sched-span stack sampler (S2)
def _blocked_in_get_next_batch(w, armed, release):
    w.arm()
    armed.set()
    release.wait(10.0)


def _check_sampler_writes_at_2s(tmp_path, threshold_s=LIS.THRESHOLD_S, only_sched=True):
    clock = {"t": 0.0}
    w = LIS.SchedStallWatch(threshold_s=threshold_s, directory=str(tmp_path), clock=lambda: clock["t"], start_thread=False,
                            logger=logging.getLogger("tp0c"))
    armed, release = threading.Event(), threading.Event()
    th = threading.Thread(target=_blocked_in_get_next_batch, args=(w, armed, release), name="sched-stand-in")
    th.start()
    try:
        assert armed.wait(5.0)
        assert w.poll_once(now=1.99) is None, "a dump before 2 s"
        path = w.poll_once(now=2.0)
        assert path and os.path.exists(path), "no dump at 2 s"
        text = open(path).read()
        assert LIS.STACK_MARK in text and "_blocked_in_get_next_batch" in text, text
        if only_sched:
            assert "_check_sampler_writes_at_2s" not in text, "the dump must hold the scheduler thread only"
        assert w.poll_once(now=2.5) is None, "one dump per span until REPEAT_S"
    finally:
        release.set()
        th.join(5.0)
    assert w.disarm() == path
    return path


def test_sampler_writes_the_sched_stack_at_2s(tmp_path):
    assert LIS.THRESHOLD_S == 2.0
    _check_sampler_writes_at_2s(tmp_path)


def test_mutant_threshold_above_2s_writes_nothing_at_2s(tmp_path):
    """MUTANT (danger direction: the 2-12 s stall passes without a stack): a later bound."""
    with pytest.raises(AssertionError):
        _check_sampler_writes_at_2s(tmp_path, threshold_s=2.5)


def test_mutant_all_threads_dump_is_caught(tmp_path, monkeypatch):
    """MUTANT: the dump names every thread -- the file must hold the scheduler thread only."""
    from flliper.srt.pdflip import stall_sampler as SS

    orig = SS.dump_stacks
    monkeypatch.setattr(SS, "dump_stacks", lambda fh, title, **k: orig(fh, title, max_frames=k.get("max_frames")))
    with pytest.raises(AssertionError):
        _check_sampler_writes_at_2s(tmp_path)


def test_repeat_dump_and_process_bound(tmp_path):
    clock = {"t": 0.0}
    w = LIS.SchedStallWatch(directory=str(tmp_path), clock=lambda: clock["t"], start_thread=False, max_dumps=3)
    w.arm()
    assert w.poll_once(now=2.0) and w.poll_once(now=9.9) is None and w.poll_once(now=10.0)
    assert w.poll_once(now=30.0) is None, "two dumps per span at most"
    w.disarm()
    w.arm()
    assert w.poll_once(now=2.0)
    w.disarm()
    w.arm()
    assert w.poll_once(now=2.0) is None and w.dumps == 3, "the process bound"


def test_loop_iter_slow_line_names_the_stack(tmp_path):
    log = logging.getLogger("tp0c-lis")
    w = LIS.SchedStallWatch(directory=str(tmp_path), start_thread=False, clock=lambda: 0.0)
    s = LIS.LoopIterSlow(threshold_s=0.0, watch=w)
    s.begin()
    s.sched_begin()
    path = w.poll_once(now=2.0)
    s.sched_end()
    with pytest.MonkeyPatch.context() as mp:
        records = []
        mp.setattr(log, "warning", lambda fmt, *a: records.append(fmt % a))
        s.end(log)
    assert records and records[0].endswith(" stack=%s" % path), records


def test_loop_iter_slow_names_a_missed_dump(tmp_path):
    w = LIS.SchedStallWatch(directory=str(tmp_path), start_thread=False)
    s = LIS.LoopIterSlow(threshold_s=0.0, watch=w)
    s.begin()
    s.sched_begin()
    s._sched_t0 -= 3.0  # the span ran 3 s, the watch never got to poll
    s.sched_end()
    assert s._stack == "missed(gil)"


def _soll3_run(w):
    s = LIS.LoopIterSlow(threshold_s=0.0, watch=w)
    entered, release = threading.Event(), threading.Event()
    orig = w._dump

    def _slow_dump(*a, **k):
        entered.set()
        release.wait(5.0)
        return orig(*a, **k)

    w._dump = _slow_dump
    s.begin()
    s.sched_begin()
    time.sleep(0.06)
    th = threading.Thread(target=w.poll_once)
    th.start()
    try:
        assert entered.wait(5.0)
        time.sleep(0.05)
        s.sched_end()
    finally:
        release.set()
        th.join(5.0)
    assert s._stack != "missed(gil)", s._stack
    assert s._stack == w.IN_FLIGHT and w._paths == {}, (s._stack, w._paths)


def test_a_dump_in_flight_is_not_read_as_missed_gil(tmp_path):
    _soll3_run(LIS.SchedStallWatch(threshold_s=0.05, poll_s=0.01, directory=str(tmp_path), start_thread=False))


def test_mutant_disarm_blind_to_the_dump_in_flight(tmp_path, monkeypatch):
    """MUTANT (9c50d482a9 SOLL-3): ``disarm`` blind to a counted dump -> ``missed(gil)`` again."""
    w = LIS.SchedStallWatch(threshold_s=0.05, poll_s=0.01, directory=str(tmp_path), start_thread=False)
    orig = w.disarm

    def blind():
        r = orig()
        return None if r == w.IN_FLIGHT else r

    monkeypatch.setattr(w, "disarm", blind)
    with pytest.raises(AssertionError):
        _soll3_run(w)


def test_switch_defaults_on_and_turns_off(monkeypatch, caplog):
    assert LIS.stack_enabled() and LIS.LoopIterSlow().watch is not None
    monkeypatch.setenv(LIS.STACK_ENV, "0")
    with caplog.at_level(logging.INFO):
        assert not LIS.stack_enabled() and LIS.LoopIterSlow().watch is None
    assert any("LOOP-ITER-SLOW-STACK BLOCKED reason=switch_off" in r.getMessage() for r in caplog.records)


def test_overlap_loop_brackets_the_sched_span():
    import inspect

    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.event_loop_overlap)
    b, c, e = (src.index(x) for x in ("_slow.sched_begin()", "plan = self.get_next_batch_to_run(", "_slow.sched_end()"))
    assert b < c < e < src.index('_slow.span("sched_ms", _h58_t0)')


def test_watch_thread_writes_on_its_own_and_says_on(tmp_path, caplog):
    """The real thread (no injected clock): a 0.3 s bound, a span held 0.8 s -> one file and one ON line with its inputs."""
    w = LIS.SchedStallWatch(threshold_s=0.3, poll_s=0.05, directory=str(tmp_path))
    with caplog.at_level(logging.INFO, logger=LIS.__name__):
        w.arm()
        time.sleep(0.8)
        path = w.disarm()
    assert path and os.path.exists(path) and LIS.STACK_MARK in open(path).read()
    on = [r.getMessage() for r in caplog.records if "LOOP-ITER-SLOW-STACK ON" in r.getMessage()]
    assert len(on) == 1 and "threshold_s=0.3" in on[0] and "max_dumps=12" in on[0], on


def test_form_b_without_an_evidence_dir_logs_the_whole_stack(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_PDFLIP_EVIDENCE_DIR", raising=False)
    assert LIS._dump_dir() is None
    w = LIS.SchedStallWatch(start_thread=False, clock=lambda: 0.0)
    w.arm()
    with caplog.at_level(logging.WARNING, logger=LIS.__name__):
        path = w.poll_once(now=2.0)
    assert path == "log"
    assert any("file not written" in r.getMessage() for r in caplog.records)
    assert any("Thread 0x" in r.getMessage() for r in caplog.records), "the stack itself is in the log"
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", "/tmp/p0c-evid-test")
    assert LIS._dump_dir() == "/tmp/p0c-evid-test"


# ------------------------------------------------------------------------------------------------ P3: the host's round tick is named (review P3)
def test_a_round_tick_gap_is_named_round_tick_host_not_other():
    """Boot A's storm: ~1 s of ``round_tick`` (the KV-DOWN publish) between two decode rounds. Spans a Form B round records: recv, round_tick (rt_kv nested)."""
    tr = G.Tracker(400, 0, 0.0)
    tr.on_batch(0.0, 3, 0, 1)
    tr.on_run_end(0.023, 3)
    tr.span("recv", 3.0)
    tr.span("round_tick", 900.0)
    tr.span("rt_kv", 880.0)
    rec = tr.on_batch(0.95, 3, 0, 1)
    assert rec["cause"] == "round_tick_host", rec
    line = G.format_spans(rec)
    assert "round_tick:900" in line and "rt_kv:880" in line, line
    top = 3.0 + 900.0
    assert abs(float(line.split("rest:")[1]) - (rec["host_ms"] - top)) < 1.0, "rt_kv is nested: it is not subtracted twice"


def test_result_host_keeps_its_precedence_and_a_small_tick_stays_other():
    tr = G.Tracker(400, 0, 0.0)
    tr.on_batch(0.0, 3, 0, 1)
    tr.span("round_tick", 20.0)
    assert tr.on_batch(0.6, 3, 0, 1)["cause"] == "other"
    tr.on_run_end(0.62, 3)
    tr.span("result", 450.0)
    tr.span("round_tick", 460.0)
    assert tr.on_batch(1.3, 3, 0, 1)["cause"] == "result_host"


def test_mutant_round_tick_span_dropped_leaves_the_storm_as_other():
    """MUTANT (danger direction: the storm stays in ``other``): the tick span removed from the record."""
    orig = G.Tracker._record

    def rec(self, gap_ms, flip, idle=False):
        self.spans.pop("round_tick", None)
        return orig(self, gap_ms, flip, idle=idle)

    tr = G.Tracker(400, 0, 0.0)
    tr.on_batch(0.0, 3, 0, 1)
    tr.span("round_tick", 900.0)
    try:
        G.Tracker._record = rec
        assert tr.on_batch(0.95, 3, 0, 1)["cause"] == "other"
    finally:
        G.Tracker._record = orig


def test_the_scheduler_times_round_tick_and_the_stale_comment_is_gone():
    import inspect

    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.get_next_batch_to_run)
    a = src.index("_formhp_hooks.round_tick(self)")
    b = src.index('_pdflip_d_decode_gap.span(self, "round_tick", _t_pfgap)')
    assert a < b < src.index("if not _solo:", a), "the span closes right after round_tick, inside the solo branch"
    assert "the D-DECODE-GAP tracker is off under FLLIPER_FORMHP" not in src


def test_round_tick_bound_records_its_two_posts_when_the_tracker_runs(monkeypatch):
    from flliper.srt import formhp_scheduler_hooks as H

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    calls = []
    fake = lambda name: types.SimpleNamespace(scheduler_tick=lambda *a, **k: calls.append(name), installed=lambda: None,
                                              scheduler_idle_tick=lambda *a, **k: calls.append(name),
                                              idle_events_armed=lambda *a, **k: False)  # formhp-cascadewake-1109 stub drift: not armed = the per-iteration tick
    mods = (fake("kv"), fake("pin"), fake("mem"), fake("zc"), fake("swap"))  # formhp-leasecut-1109: 5 modules, no lease slot
    monkeypatch.setattr(H, "_DGAP", G)
    monkeypatch.setattr(H, "handback_tick", lambda *a, **k: None)
    monkeypatch.setattr(H, "_side_pause", lambda *_a: False)
    s = _sched()
    s._srest_tp_tag = "TP0"
    tr = G.tracker(s)
    assert tr is not None
    G.on_batch(s, _Batch(), now=1.0)  # a decode round opens the gap the spans are charged to
    H._round_tick_bound(s, mods)
    assert "rt_kv" in tr.spans and "rt_swap" in tr.spans, tr.spans
    assert calls[0] == "kv" and calls[-1] == "swap", calls


# ------------------------------------------------------------------------------------------------ P6: LOOP-ITER-SLOW quotas and the sampler bound
def _slow_iter(s, span, ms, log, with_stack=None):
    s.begin()
    s._t0 -= ms / 1e3  # the iteration took ms
    s._spans = {span: float(ms)}
    s._stack = with_stack
    lines = []
    log.warning = lambda fmt, *a: lines.append(fmt % a)
    s.end(log)
    return lines


def test_prefill_chunks_do_not_use_up_the_lines_of_the_stalls():
    log = logging.getLogger("tp0c-quota")
    s = LIS.LoopIterSlow(threshold_s=2.0, watch=None)
    printed = sum(bool(_slow_iter(s, "run_ms", 2100.0, log)) for _ in range(LIS.MAX_LINES + 15))
    assert printed == LIS.MAX_LINES, "the run-dominated iterations have their own bounded quota"
    assert s.lines_left == LIS.MAX_LINES, "the host-side quota is untouched by them"
    assert _slow_iter(s, "sched_ms", 3000.0, log), "a stall in the sched span still prints after 35 big chunks"
    assert s.lines_left == LIS.MAX_LINES - 1


def test_mutant_one_shared_quota_lets_the_chunks_eat_the_stall_lines():
    """MUTANT (danger direction: the line of the stall is gone): both causes on one counter."""
    log = logging.getLogger("tp0c-quota-m")
    s = LIS.LoopIterSlow(threshold_s=2.0, watch=None)
    orig_end = LIS.LoopIterSlow.end

    def shared(self, logger):
        self.run_lines_left = self.lines_left
        orig_end(self, logger)
        self.lines_left = min(self.lines_left, self.run_lines_left)

    LIS.LoopIterSlow.end = shared
    try:
        for _ in range(LIS.MAX_LINES + 5):
            _slow_iter(s, "run_ms", 2100.0, log)
        with pytest.raises(AssertionError):
            assert _slow_iter(s, "sched_ms", 3000.0, log)
    finally:
        LIS.LoopIterSlow.end = orig_end


def test_a_line_with_a_stack_is_never_withheld():
    log = logging.getLogger("tp0c-quota-s")
    s = LIS.LoopIterSlow(threshold_s=2.0, watch=None)
    s.lines_left = s.run_lines_left = 0
    assert _slow_iter(s, "sched_ms", 3000.0, log, with_stack="/x/stack.txt")[0].endswith(" stack=/x/stack.txt")
    assert not _slow_iter(s, "sched_ms", 3000.0, log)


def test_the_sampler_bound_has_a_switch_and_defaults_to_2s(monkeypatch):
    monkeypatch.delenv(LIS.STACK_THRESHOLD_ENV, raising=False)
    assert LIS.stack_threshold_s() == 2.0 and LIS.LoopIterSlow().watch.threshold_s == 2.0
    monkeypatch.setenv(LIS.STACK_THRESHOLD_ENV, "0.8")
    assert LIS.stack_threshold_s() == 0.8 and LIS.LoopIterSlow().watch.threshold_s == 0.8
    monkeypatch.setenv(LIS.STACK_THRESHOLD_ENV, "garbage")
    assert LIS.stack_threshold_s() == 2.0
    monkeypatch.setenv(LIS.STACK_THRESHOLD_ENV, "-1")
    assert LIS.stack_threshold_s() == 2.0
