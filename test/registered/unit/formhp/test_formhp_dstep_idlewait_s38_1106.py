# SPDX-License-Identifier: Apache-2.0
"""§38: FORMHP-DSTEP keeps the scheduler thread's DELIBERATE GIL-free idle wait (§36: the RUN's idle iteration on the next round's seq word)
apart from GIL / device blocking (230dp: "GIL-Warten" = sleep_ms read 41.3 ms per round against 20.5 before §36, while §36's idle wait was
35.65 ms per round)."""

import inspect
import types

from flliper.srt import formhp_dstep as ds


def test_sleep_is_split_into_the_idle_wait_and_the_rest():
    reads = iter([(10e6, 1e6), (10e6 + 2 * 5e6, 1e6 + 2 * 0.5e6)])      # 2 rounds: run 5 ms, rq 0.5 ms per round
    c = ds.ThreadCensus(read=lambda path: next(reads), proc_cpu=lambda: None, threads=lambda: [])
    ds._IDLE_WAIT_NS[0] = 0
    c.sample(2, 100.0)                                                   # primes
    ds.note_idle_wait(int(2 * 30e6))                                     # 30 ms of deliberate wait per round
    out = c.sample(2, 2 * 50.0)                                          # 50 ms wall per round
    assert out[0] == "run_ms=5.00 rq_ms=0.50 sleep_ms=44.50 idle_wait_ms=30.00 blocked_ms=14.50"


def test_no_idle_wait_keeps_blocked_equal_to_sleep_and_unreadable_names_the_fields():
    reads = iter([(0.0, 0.0), (2e6, 0.0)])
    c = ds.ThreadCensus(read=lambda path: next(reads), proc_cpu=lambda: None, threads=lambda: [])
    c.sample(1, 10.0)
    out = c.sample(1, 10.0)
    assert out[0] == "run_ms=2.00 rq_ms=0.00 sleep_ms=8.00 idle_wait_ms=0.00 blocked_ms=8.00"
    none = ds.ThreadCensus(read=lambda path: None, proc_cpu=lambda: None, threads=lambda: [])
    assert none.sample(1, 10.0)[0] == "run_ms=- rq_ms=- sleep_ms=- idle_wait_ms=- blocked_ms=-"


def test_the_run_idle_wait_books_into_dstep_and_sched_own_core_reads_blocked():
    from flliper.srt.speculative import formhp_round_run_sched as rs

    assert "_dstep.note_idle_wait(dt)" in inspect.getsource(rs._idle_wait)
    src = inspect.getsource(ds)
    assert 'search(r"blocked_ms=([0-9.]+)", _j) or _re2.search(r"sleep_ms=([0-9.]+)", _j)' in src
    st = rs.SchedRun(types.SimpleNamespace())
    before = ds._IDLE_WAIT_NS[0]

    class _RW:   # formhp-runwake-1109: the idle wait is the process's poller; a short real wait stands in
        attached = True

        def wait(self, timeout_s=None, **kw):
            import time as _t
            _t.sleep(0.001)
            return ("pub",)

        def note_sched(self, iters, rounds):
            pass

    drv = types.SimpleNamespace(ring=types.SimpleNamespace(seq_host=lambda r: 0x1000), consumed=types.SimpleNamespace(value=1), L=None, wake_capable=True)
    orig = rs._runwake.get
    rs._runwake.get = lambda: _RW()
    try:
        rs._idle_wait(st, drv)
    finally:
        rs._runwake.get = orig
    assert ds._IDLE_WAIT_NS[0] > before and st.idle_waits == 1
