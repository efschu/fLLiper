"""M1' (forward-paketplan-v4-1103 §3, review forward-paketplan-v3-review-1103 K-1 / H-4): instruments only, no product decision.

* M1'a -- the DECODE-HOST-SPLIT device probe reads the C++ round-tail rounds: the engine round brackets its command with DEXT_BEGIN /
  DEXT_END and tags the round ``cxx``; such rounds are reported apart (``gpu_cxx_*``), the Python-tail ``gpu_*`` keep their meaning.
  Live before (230az/230ba): ``gpu_n=0 gpu_unread=64`` in ~99 % of the K1 lines.
* M1'b -- LOOP-ITER-SLOW-STACK: poll / max_dumps from the env, a TAIL tier (default 30 ms, rate-limited) beside the 2-s tier.
* M1'c -- FORMHP-DSTEP means and sums beside the medians.

Danger directions named by mutants: a cxx round that mixes into the Python-tail fields (wrong budget), a bracket that is not around
the command (the tail span is not the tail), a tail tier that eats the 2-s tier's quota (a stall without a stack), a tail tier
without a rate limit (dump storm on the scheduler thread's GIL).
"""

from __future__ import annotations

import functools
import logging
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.managers.scheduler_components import decode_host_split as dhs
from flliper.srt.managers.scheduler_components import loop_iter_slow as LIS
from flliper.srt.managers.scheduler_components.decode_host_split import (
    MARK_DEXT_BEGIN,
    MARK_DEXT_END,
    MARK_DRAFT_BEGIN,
    MARK_DRAFT_END,
    MARK_VERIFY_END,
    MARK_VERIFY_LAUNCH,
    DecodeHostSplit,
    DeviceGapProbe,
    SplitCounters,
)
from flliper.srt.managers.scheduler_components.host_round_cost import HostCostCounters
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


# ------------------------------------------------------------------------------------------------ scripted device events
class _Dev:
    def __init__(self):
        self.now = 0.0
        self.at = 0.0
        self.syncs = 0
        self.capturing = False


class _Ev:
    def __init__(self, dev):
        self._dev = dev
        self.t = None

    def record(self):
        self.t = self._dev.at

    def query(self):
        return self.t is not None and self._dev.now >= self.t

    def elapsed_time(self, other):
        assert self.query() and other.query()
        return other.t - self.t

    def synchronize(self):  # pragma: no cover - must never run
        self._dev.syncs += 1
        raise AssertionError("the instrument synchronized the device")


class _Backend:
    def __init__(self, dev):
        self.dev = dev

    def event(self):
        return _Ev(self.dev)

    def is_capturing(self):
        return self.dev.capturing


#: K1 shape of 230az (ms): draft 3.4, verify 16.9, the engine tail (accept .. chained draft) 4.2
PY_ROUND = dict(draft=1.2, gap_ple=1.5, verify=16.9, accept=0.3, dext=0.7, gap_round=1.1)
CXX_ROUND = dict(draft=0.2, gap_ple=0.4, verify=16.9, accept=0.05, dext=4.2, gap_round=0.6)


def _round(probe, dev, rid, r, *, cxx=False):
    probe.begin(rid)
    for point, key in ((MARK_DRAFT_BEGIN, None), (MARK_DRAFT_END, "draft"), (MARK_VERIFY_LAUNCH, "gap_ple"),
                       (MARK_VERIFY_END, "verify"), (MARK_DEXT_BEGIN, "accept"), (MARK_DEXT_END, "dext")):
        if key:
            dev.at += r[key]
        if point == MARK_DEXT_BEGIN and cxx:
            probe.tag("cxx")
        probe.mark(point)
    dev.at += r["gap_round"]


# ------------------------------------------------------------------------------------------------ M1'a probe
def test_cxx_rounds_are_read_and_kept_apart():
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    for rid in range(10, 14):
        _round(p, dev, rid, CXX_ROUND, cxx=True)
    _round(p, dev, 14, PY_ROUND)
    _round(p, dev, 15, PY_ROUND)
    p.end()
    dev.now = 1e9
    got = p.harvest()
    assert [g.round_id for g in got] == [10, 11, 12, 13, 14, 15] and p.unread == 0 and dev.syncs == 0
    assert [g.tail for g in got] == ["cxx"] * 4 + ["py"] * 2
    g = got[2]
    assert g.dext_ms == pytest.approx(4.2) and g.accept_ms == pytest.approx(0.05) and g.verify_ms == pytest.approx(16.9)
    assert g.gap_round_ms == pytest.approx(0.6)
    # the pair cxx -> py is neither gap (the cxx tail ends after the chained draft, the Python tail before it)
    assert got[4].gap_round_ms is None and got[5].gap_round_ms == pytest.approx(1.1)


def test_period_line_reports_cxx_apart_and_python_fields_unchanged():
    gpu = []
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    dev.now = 1e9  # the device is done with everything the host queued (harvest runs behind the host)
    for rid in range(20):
        _round(p, dev, rid, CXX_ROUND if rid < 16 else PY_ROUND, cxx=rid < 16)
        gpu += p.harvest()
    p.end()
    gpu += p.harvest()
    line = DecodeHostSplit.period_line([], gpu, rank=0, gpu_unread=0)
    kv = dict(t.split("=", 1) for t in line.split(" (")[0].split() if "=" in t)
    assert kv["gpu_n"] == "20" and kv["gpu_cxx_n"] == "16"
    assert kv["gpu_dext_ms"] == "0.7/0.7" and kv["gpu_accept_ms"] == "0.3/0.3", "Python-tail fields must hold Python rounds only"
    assert kv["gpu_cxx_tail_ms"] == "4.2/4.2" and kv["gpu_cxx_pre_ms"] == "0.1/0.1" and kv["gpu_cxx_verify_ms"] == "16.9/16.9"
    assert kv["gpu_cxx_gap_round_ms"] == "0.6/0.6" and kv["gpu_cxx_idle_ms"] == "1.1/1.1", \
        "review A: gpu_cxx_idle = gap_round + gap_ple + pre = 0.6 + 0.4 + 0.05"
    empty = DecodeHostSplit.period_line([], [], rank=0)
    assert "gpu_cxx_n=0 gpu_cxx_draft_ms=- " in empty and "gpu_cxx_idle_ms=- (" in empty


def test_mutant_cxx_rounds_mixed_into_python_fields_is_caught(monkeypatch):
    """MUTANT (danger: the K1 budget reads the engine stretch as 'dext'): every round counted as Python tail."""
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    monkeypatch.setattr(DeviceGapProbe, "tag", lambda self, tail: None)
    for rid in range(4):
        _round(p, dev, rid, CXX_ROUND, cxx=True)
    _round(p, dev, 4, PY_ROUND)
    p.end()
    dev.now = 1e9
    line = DecodeHostSplit.period_line([], p.harvest(), rank=0)
    with pytest.raises(AssertionError):
        assert "gpu_dext_ms=0.7/0.7" in line and "gpu_cxx_n=4" in line, line


def test_a_tag_outside_a_round_is_inert_and_a_new_round_starts_as_python():
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    p.tag("cxx")  # no round open
    _round(p, dev, 1, CXX_ROUND, cxx=True)
    _round(p, dev, 2, PY_ROUND)  # same slot ring, next slot: tag reset by begin
    for _ in range(DeviceGapProbe.DEPTH):  # wrap the ring onto slot 0 again
        _round(p, dev, 3, PY_ROUND)
    p.end()
    dev.now = 1e9
    assert all(g.tail == "py" for g in p.harvest())


# ------------------------------------------------------------------------------------------------ M1'a feed (DflashRoundSplit)
def test_cxx_tail_feed_closes_the_round_like_the_python_tail(monkeypatch):
    from flliper.srt.speculative import dflash_host_split as fhs

    clock = {"t": 100.0}
    c, h49 = SplitCounters(), HostCostCounters()
    dev = _Dev()
    split = DecodeHostSplit(rank=0, period=0, counters=c, h49=h49, probe=DeviceGapProbe(backend=_Backend(dev)))
    monkeypatch.setattr(dhs, "SPLIT", c)
    dhs.register_active(split)
    try:
        r = fhs.DflashRoundSplit(clock=lambda: clock["t"])
        split.on_round_open(round_id=7, mono=1.0)
        r.begin()
        clock["t"] += 0.003
        r.draft_end()
        r.vprep_end()
        r.launch_begin()
        clock["t"] += 0.017
        r.launch_end()
        clock["t"] += 0.0002  # the engine round's gates
        r.cxx_tail_begin()
        clock["t"] += 0.0012  # statics copy + run_command
        r.cxx_tail_end()
        split.on_round_end(mono=1.025)
        assert split.probe._mask[0] == dhs._FULL, "all six marks in a cxx round"
        assert split.probe._tail[0] == "cxx"
        assert c.accept_ms == pytest.approx(0.2, abs=1e-6) and c.dext_ms == pytest.approx(1.2, abs=1e-6)
        dev.now = 1e9
        got = split.probe.harvest()
        assert [g.tail for g in got] == ["cxx"] and split.probe.unread == 0
    finally:
        dhs.register_active(None)


# ------------------------------------------------------------------------------------------------ M1'a call sites in the engine round
def _armed_tail(monkeypatch, *, fail=False):
    import torch

    from flliper.srt.speculative import dflash_draft_chain as dc
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_loop as rl

    events = []

    class _Mapper:
        _epoch, _alloc_ub_total, _host_free_lb = 41, 1000, 500

        def _drain_pending(self):
            events.append("drain")

        def _poll_snapshot(self):
            pass

    class _Res:
        status = rl.ERROR if fail else rl.DONE

    class _Eng:
        def run_command(self, pid, rnd, timeout_s=0):
            events.append("run_command")
            return _Res()

        def describe_error(self, r):
            return "scripted"

    class _Feed:
        def cxx_tail_begin(self):
            events.append("begin")

        def cxx_tail_end(self):
            events.append("end")

    st = dc.DraftChainState.__new__(dc.DraftChainState)
    st.pending, st.launched, st.mode = None, 0, "armed"
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=_Mapper(), _fwd_seq=1, _selector_sample=None,
                              _release_target_context_hidden=lambda lo: None, _h58_round=_Feed())
    w.__dict__["_draft_chain"] = st
    t = ct.CxxTail(w)
    t.engine = _Eng()
    t.ring = ct.ResultRing(block=8, ring=8, backend="mmap")
    bs = 2
    outs = (torch.zeros(bs, 8, dtype=torch.int64), torch.zeros(bs, dtype=torch.int32), torch.zeros(bs, dtype=torch.int64),
            torch.zeros(bs, dtype=torch.int32), torch.tensor([5, 6]), torch.tensor([90, 91]))
    e = ct.Entry(key=(bs, False, 0), state="armed", pid=3, outs=outs)
    e.statics = [torch.zeros(bs, dtype=torch.int64) for _ in range(4)]
    batch = types.SimpleNamespace(req_pool_indices=torch.tensor([4, 9]), seq_lens=torch.tensor([88, 89]), reqs=[object(), object()],
                                  mamba_track_indices=None)
    c = ct.RoundCtx(batch=batch, bs=bs, prefix_lens=torch.tensor([88, 89]), seq_lens_pre_verify=torch.tensor([88, 89]),
                    on_publish=functools.partial(lambda *a: None, batch.req_pool_indices), draft_input=None, logits_output="LO",
                    sampling_info=None, vocab_target_predict=None, grammar_vocab_mask=None, ak_widths=None, seq_lens_cpu_ready=None)
    return t, e, c, events


def test_engine_round_brackets_the_command(monkeypatch):
    t, e, c, events = _armed_tail(monkeypatch)
    try:
        monkeypatch.setattr(t, "_gates", lambda e, c: "")
        t._engine_round(e, c)
        assert events == ["begin", "drain", "run_command", "end"], events
    finally:
        t.ring.close()


def test_closed_gate_marks_nothing_and_a_failed_command_leaves_the_round_open(monkeypatch):
    t, e, c, events = _armed_tail(monkeypatch)
    try:
        monkeypatch.setattr(t, "_gates", lambda e, c: "plan_sig")
        assert t._engine_round(e, c) is None and events == [], "a closed gate falls back to the Python tail, which marks itself"
    finally:
        t.ring.close()
    t, e, c, events = _armed_tail(monkeypatch, fail=True)
    try:
        monkeypatch.setattr(t, "_gates", lambda e, c: "")
        with pytest.raises(RuntimeError):
            t._engine_round(e, c)
        assert events == ["begin", "drain", "run_command"], "no DEXT_END for a failed command: the round is dropped and counted"
    finally:
        t.ring.close()


def test_a_broken_feed_never_raises_into_the_round(monkeypatch):
    t, e, c, events = _armed_tail(monkeypatch)
    try:
        def boom():
            raise RuntimeError("feed")

        t.w._h58_round = types.SimpleNamespace(cxx_tail_begin=boom, cxx_tail_end=boom)
        monkeypatch.setattr(t, "_gates", lambda e, c: "")
        assert t._engine_round(e, c) is not None
    finally:
        t.ring.close()


# ------------------------------------------------------------------------------------------------ M1'b tail tier
def _watch(tmp_path, **k):
    return LIS.SchedStallWatch(directory=str(tmp_path), start_thread=False, clock=lambda: 0.0, **k)


def test_settings_from_env_and_defaults():
    ws = LIS.watch_settings(env={})
    assert ws["tail_s"] == 0.03 and ws["poll_s"] == pytest.approx(0.015) and ws["max_dumps"] == 12
    assert ws["tail_every_s"] == 10.0 and ws["tail_max"] == 240 and ws["threshold_s"] == 2.0
    ws = LIS.watch_settings(env={LIS.TAIL_ENV: "0.05", LIS.STACK_POLL_ENV: "0.01", LIS.STACK_MAX_ENV: "40",
                                 LIS.TAIL_EVERY_ENV: "2", LIS.TAIL_MAX_ENV: "9", LIS.STACK_THRESHOLD_ENV: "0.5"})
    assert ws == {"threshold_s": 0.5, "poll_s": 0.01, "max_dumps": 40, "tail_s": 0.05, "tail_every_s": 2.0, "tail_max": 9}
    off = LIS.watch_settings(env={LIS.TAIL_ENV: "0"})
    assert off["tail_s"] == 0.0 and off["poll_s"] == LIS.POLL_S
    assert LIS.watch_settings(env={LIS.STACK_POLL_ENV: "junk"})["poll_s"] == pytest.approx(0.015)


def test_loop_iter_slow_builds_the_watch_from_the_env(monkeypatch, caplog):
    monkeypatch.setenv(LIS.TAIL_ENV, "0.04")
    monkeypatch.setenv(LIS.STACK_MAX_ENV, "20")
    w = LIS.LoopIterSlow().watch
    assert w.tail_s == 0.04 and w.max_dumps == 20 and w.poll_s == pytest.approx(0.02) and w.threshold_s == 2.0


def test_tail_tier_dumps_once_per_span_rate_limited(tmp_path):
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=10.0, tail_max=3)
    w.arm()
    assert w.poll_once(now=0.02) is None, "below tail_s"
    p = w.poll_once(now=0.031)
    assert p and os.path.basename(p).startswith("loopiter_tail_stack_") and "tier=tail" in open(p).read()
    assert w.poll_once(now=0.5) is None, "one tail dump per span"
    assert w.disarm() is None, "a tail dump is no stack= of the LOOP-ITER-SLOW line"
    w._armed_at = None
    w.arm()
    w._armed_at = 1.0
    assert w.poll_once(now=1.05) is None, "rate limit: 10 s since the last tail dump"
    w.disarm()
    w.arm()
    w._armed_at = 20.0
    assert w.poll_once(now=20.05) and w.tail_dumps == 2 and w.dumps == 0


def test_tail_tier_leaves_the_stall_tier_quota_and_repeat(tmp_path):
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=0.0, tail_max=100, max_dumps=2)
    w.arm()
    assert w.poll_once(now=0.04) and w.tail_dumps == 1 and w.dumps == 0
    p = w.poll_once(now=2.0)
    assert p and "loopiter_sched_stack_" in p and w.dumps == 1, "the same span still gets its 2-s stack"
    assert w.disarm() == p


def test_mutant_tail_dumps_counted_on_the_stall_quota_is_caught(tmp_path, monkeypatch):
    """MUTANT (danger: the tail tier uses up the 2-s tier, the next real stall has no stack)."""
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=0.0, tail_max=100, max_dumps=1)
    orig = w._poll_tail

    def eats(*a):
        r = orig(*a)
        if r:
            w.dumps += 1
        return r

    monkeypatch.setattr(w, "_poll_tail", eats)
    w.arm()
    w.poll_once(now=0.04)
    with pytest.raises(AssertionError):
        assert w.poll_once(now=2.0), "no 2-s stack left"


def test_mutant_tail_without_rate_limit_is_caught(tmp_path):
    """MUTANT (danger: a dump every slow span = the GIL taken ~once per second by KV-DOWN alone)."""
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=0.0, tail_max=1000)
    n = 0
    for i in range(20):
        w.arm()
        w._armed_at = float(i)
        n += bool(w.poll_once(now=i + 0.05))
        w.disarm()
    assert n == 20  # the mutant shape (every_s 0) dumps every span
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=10.0, tail_max=1000)
    n = 0
    for i in range(20):
        w.arm()
        w._armed_at = float(i)
        n += bool(w.poll_once(now=i + 0.05))
        w.disarm()
    assert n == 2, "the default shape: one per 10 s"


def test_tail_tier_off_and_its_on_line(tmp_path, caplog):
    w = _watch(tmp_path, tail_s=0.0)
    w.arm()
    assert w.poll_once(now=0.5) is None and w.tail_dumps == 0
    w2 = LIS.SchedStallWatch(threshold_s=2.0, poll_s=0.015, directory=str(tmp_path), tail_s=0.03)
    with caplog.at_level(logging.INFO, logger=LIS.__name__):
        w2.arm()
        w2.disarm()
    on = [r.getMessage() for r in caplog.records if "LOOP-ITER-SLOW-STACK ON" in r.getMessage()]
    assert len(on) == 1 and "tail_s=0.030 tail_every_s=10.0 tail_max=240 idle_poll_s=0.10 hunt_s=2.0" in on[0] and "poll_s=0.015" in on[0], on


# ------------------------------------------------------------------------------------------------ M1'c DSTEP means
def test_dstep_line_carries_means_sums_and_cover():
    from flliper.srt import formhp_dstep as D

    clock = {"t": 0.0}
    lines = []
    d = D.FormhpDStep(4, clock=lambda: clock["t"], emit=lines.append, cpu_clock=None, census=None, pace=0)
    walls = [(10.0, 2.0), (10.0, 2.0), (10.0, 2.0), (40.0, 2.0), (10.0, 2.0)]  # (v_replay ms, s_rest ms): one tail round
    for vr, rest in walls:
        d.begin(8)
        clock["t"] += vr / 1000.0
        d.mark("v_replay")
        clock["t"] += 0.001
        d.mark("x_cxx")
        clock["t"] += 0.0005  # after the last mark: no mark takes it
        d.end()
        clock["t"] += rest / 1000.0
    assert len(lines) == 1, "one line once 4 walls are counted"
    kv = D.parse_dstep_line(lines[0])
    # walls (begin -> next begin) of rounds 1..4: 13.5, 13.5, 13.5, 43.5 ms
    assert kv["wall_ms"] == "13.50/43.50" and kv["wall_mean_ms"] == "21.00" and kv["wall_sum_ms"] == "84.0"
    by = dict(x.split(":") for x in kv["mean_by"].split(","))
    assert float(by["x_cxx"]) == pytest.approx(1.0) and float(by["s_rest"]) == pytest.approx(2.0)
    assert float(by["v_replay"]) == pytest.approx(16.0), "the mark series hold the line's round too (as the medians do)"
    # marked per round = wall - 0.5 ms (the stretch after the last mark is in no mark): 82 of 84 ms
    assert float(kv["mean_cover_pct"]) == pytest.approx(100.0 * 82.0 / 84.0, abs=0.1)
    assert re.search(r" mean_cover_pct=[0-9.]+ ", lines[0]) and "wall_mean/mean_by = means" in lines[0]


def test_mutant_cover_from_unpaired_series_is_caught():
    """MUTANT (danger: a budget that 'closes' by construction): cover from the mark means instead of the paired rounds."""
    from flliper.srt import formhp_dstep as D

    clock = {"t": 0.0}
    lines = []
    d = D.FormhpDStep(2, clock=lambda: clock["t"], emit=lines.append, cpu_clock=None, census=None, pace=0)
    for vr in (10.0, 10.0, 90.0):
        d.begin(8)
        clock["t"] += vr / 1000.0
        d.mark("v_replay")
        d.end()
        clock["t"] += 0.002
    kv = D.parse_dstep_line(lines[0])
    by = dict(x.split(":") for x in kv["mean_by"].split(","))
    naive = 100.0 * sum(float(v) for v in by.values()) / float(kv["wall_mean_ms"])
    assert float(kv["mean_cover_pct"]) == pytest.approx(100.0, abs=0.1)
    with pytest.raises(AssertionError):
        assert naive == pytest.approx(100.0, abs=0.1), naive


def test_fast_poll_only_inside_the_hunt_window(tmp_path):
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=10.0, tail_max=100, poll_s=0.015)
    assert w.idle_poll_s == LIS.POLL_S
    assert w.next_sleep_s(now=0.0) == 0.015, "the first hunt opens at once"
    assert w.next_sleep_s(now=1.9) == 0.015
    assert w.next_sleep_s(now=2.1) == LIS.POLL_S, "a fruitless hunt ends after TAIL_HUNT_S"
    assert w.next_sleep_s(now=5.0) == LIS.POLL_S, "and pauses tail_every_s"
    assert w.next_sleep_s(now=12.2) == 0.015, "the next hunt"
    w.arm()
    w._armed_at = 12.2
    assert w.poll_once(now=12.25)  # caught: the rate limit restarts from here
    w.disarm()
    assert w.next_sleep_s(now=12.3) == LIS.POLL_S and w.next_sleep_s(now=22.26) == 0.015
    used = _watch(tmp_path, tail_s=0.03, tail_every_s=0.0, tail_max=1, poll_s=0.015)
    used.arm()
    assert used.poll_once(now=0.05) and used.next_sleep_s(now=0.06) == LIS.POLL_S, "quota used up: no more fast poll"
    off = _watch(tmp_path, tail_s=0.0, poll_s=0.05)
    assert off.next_sleep_s(now=0.0) == 0.05, "tail tier off: the 2-s tier's poll, as before"


def test_mutant_permanent_fast_poll_is_caught(tmp_path):
    """MUTANT (danger: ~0.6 % of the scheduler thread for GIL hand-overs, always): the fast poll outside a hunt."""
    w = _watch(tmp_path, tail_s=0.03, tail_every_s=10.0, tail_max=100, poll_s=0.015)
    fast = sum(w.next_sleep_s(now=t / 10.0) == 0.015 for t in range(0, 1200))  # 120 s at 0.1-s steps
    assert fast <= 0.25 * 1200, fast
    w.idle_poll_s = w.poll_s  # the mutant
    fast = sum(w.next_sleep_s(now=t / 10.0) == 0.015 for t in range(0, 1200))
    with pytest.raises(AssertionError):
        assert fast <= 0.25 * 1200, fast


# ------------------------------------------------------------------------------------------------ M1'a review follow-ups (A + B)


def test_cxx_idle_counts_the_pre_and_the_python_idle_does_not():
    """Review A: on the engine tail the pre (verify end -> the command) is device idle -- the card waits on the gates."""
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    _round(p, dev, 1, CXX_ROUND, cxx=True)
    _round(p, dev, 2, CXX_ROUND, cxx=True)
    _round(p, dev, 3, PY_ROUND)
    _round(p, dev, 4, PY_ROUND)
    p.end()
    dev.now = 1e9
    got = p.harvest()
    assert [g.round_id for g in got] == [1, 2, 3, 4]
    cx, py = got[1], got[3]  # each one preceded by its own tail kind: gap_round is set
    assert cx.idle_ms == pytest.approx(CXX_ROUND["gap_round"] + CXX_ROUND["gap_ple"] + CXX_ROUND["accept"])
    assert py.idle_ms == pytest.approx(PY_ROUND["gap_round"] + PY_ROUND["gap_ple"]), \
        "the Python tail's accept is real device work and must stay out of gpu_idle"
    # the first gap_round is None (no preceding harvested round): the idle stays None too
    dev2 = _Dev()
    p2 = DeviceGapProbe(backend=_Backend(dev2))
    _round(p2, dev2, 9, PY_ROUND)
    p2.end()
    dev2.now = 1e9
    assert p2.harvest()[0].idle_ms is None


def test_mutant_cxx_idle_without_the_pre_is_caught():
    """MUTANT (danger: the engine round's gate wait missing from the idle budget): idle = gap_round + gap_ple also for cxx."""
    dev = _Dev()
    p = DeviceGapProbe(backend=_Backend(dev))
    _round(p, dev, 1, CXX_ROUND, cxx=True)
    _round(p, dev, 2, CXX_ROUND, cxx=True)
    p.end()
    dev.now = 1e9
    cx = p.harvest()[1]
    without_pre = CXX_ROUND["gap_round"] + CXX_ROUND["gap_ple"]
    assert cx.idle_ms == pytest.approx(without_pre + CXX_ROUND["accept"])
    with pytest.raises(AssertionError):
        assert cx.idle_ms == pytest.approx(without_pre), cx.idle_ms


class _QEv(_Ev):
    """An event that counts its ``query`` calls (review B: how many queries one harvest pass costs)."""

    def __init__(self, dev):
        super().__init__(dev)
        self.queries = 0

    def query(self):
        self.queries += 1
        return super().query()


class _QBackend(_Backend):
    def event(self):
        return _QEv(self.dev)


def test_harvest_polls_with_one_query_while_the_round_is_pending():
    """Review B: while the last mark has not completed, one query decides -- the other five are not polled."""
    dev = _Dev()
    p = DeviceGapProbe(backend=_QBackend(dev))
    _round(p, dev, 1, CXX_ROUND, cxx=True)
    p.end()
    ev = p._events[0]
    last_t = ev[MARK_DEXT_END].t
    dev.now = last_t - 0.01  # the device finished marks 0..4, the last one is still queued
    assert p.harvest() == [] and p.unread == 0
    polled = sum(e.queries for e in ev)
    assert polled == 1, f"the waiting pass must cost one query, not {polled}"
    dev.now = last_t  # the round readable now
    got = p.harvest()
    assert [g.round_id for g in got] == [1]
    g = got[0]
    assert g.dext_ms == pytest.approx(4.2) and g.gap_round_ms is None and g.tail == "cxx"
    assert all(e.queries >= 1 for e in ev), "the ready pass checks every event before elapsed_time"
    # a pending second round must not be read early and must not cost more than one query
    _round(p, dev, 2, PY_ROUND)
    p.end()
    dev.now = p._events[1][MARK_DEXT_END].t - 0.01
    p._events[1][0].queries = p._events[1][1].queries = 0
    assert p.harvest() == []
    assert p._events[1][5].queries == 1 and p._events[1][0].queries == 0 and p._events[1][1].queries == 0


def test_mutant_all_six_polled_while_pending_is_caught():
    """MUTANT (danger: six queries per polling round while the device lags the host): the old all() check first."""
    dev = _Dev()
    p = DeviceGapProbe(backend=_QBackend(dev))
    _round(p, dev, 1, PY_ROUND)
    p.end()
    ev = p._events[0]
    dev.now = ev[MARK_DEXT_END].t - 0.01
    assert p.harvest() == []
    polled = sum(e.queries for e in ev)
    assert polled <= 1, polled  # the mutant re-reads the already-done marks too: 6
