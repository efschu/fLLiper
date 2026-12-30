"""nemochonk-1220 (v20b): the long-GC line tells CPU work from a blocked pass.

``cpu=`` is the thread's CPU time from the pass's start to its stop (time.thread_time), ``collected=`` / ``uncollectable=`` the
pass's garbage (the callback's info), and a generation-2 pass adds ``majflt`` / ``vcsw`` / ``ivcsw`` (one getrusage at start and
stop: page-ins, waits, preemption).

v20c (21.12., main): EVERY long pass names ``majflt`` / ``minflt`` / ``vcsw`` / ``ivcsw`` and the
collecting ``thread`` -- betrieb 53b724747d TP0 "Generation 0 | Duration: 0.0787s ... cpu=0.0101s (13% of the pass)
collected=635": 69 ms off the CPU in a young pass, and the v20b line said neither why nor in which thread.

Device: betrieb 057e550b1c TP0 "LONG GARBAGE COLLECTION DETECTED | Generation 2 | Duration: 0.5978s | # Objects: gen0=21,
gen1=0, gen2=33896" with VmSwap 0 kB on every rank. The old line could not say whether the 0.6 s were finalizers
(two torch profiles, their event objects freed after the export), page-ins or a wait.
"""
import gc
import inspect
import re
import textwrap
import threading
import time

import pytest

from flliper.srt.utils import common

_LINE = re.compile(r"LONG GARBAGE COLLECTION DETECTED \| Generation (\d) \| Duration: ([0-9.]+)s \| # Objects: [^|]*\| "
                   r"cpu=([0-9.]+)s \((\d+)% of the pass\) collected=(\d+) uncollectable=(\d+)"
                   r"(?: majflt=\+(\d+) minflt=\+(\d+) vcsw=\+(\d+) ivcsw=\+(\d+))? thread=\"([^\"]*)\" \| This may cause")


class _Sleeper:
    """A cycle whose finalizer WAITS: time.sleep lets the GIL go and takes the thread off the CPU."""

    def __init__(self, s):
        self.s = s
        self.me = self

    def __del__(self):
        time.sleep(self.s)


class _Spinner:
    """A cycle whose finalizer COMPUTES: the thread's CPU time grows with the wall time."""

    def __init__(self, s):
        self.s = s
        self.me = self

    def __del__(self):
        end = time.thread_time() + self.s
        x = 0
        while time.thread_time() < end:
            x += 1


@pytest.fixture
def lines(monkeypatch):
    out = []

    class _Log:
        def warn(self, msg):
            out.append(msg)

        warning = warn

    monkeypatch.setattr(common, "logger", _Log())
    gc.collect()  # the process's own garbage first: the armed pass below collects only the test's cycle
    n0 = len(gc.callbacks)
    yield out
    del gc.callbacks[n0:]


def _one_pass(lines, cls, s, gen=2, configure=None):
    (configure or common.configure_gc_warning)(0.05)
    cls(s)  # unreachable at once: only the cycle keeps it
    gc.collect(gen)
    got = [m for m in (_LINE.search(x) for x in lines) if m]
    assert len(got) == 1, lines
    return got[0]


def _blocked(m):
    """The finalizer's 0.12 s wait is off the CPU: wall minus CPU time covers it. (The pass's own traversal is CPU work and
    grows with the heap the earlier tests of a run leave behind -- 778 632 generation-2 objects, cpu=0.2876s of 0.4077s in the
    joint run -- so the share alone does not say it.)"""
    dur, cpu = float(m.group(2)), float(m.group(3))
    assert dur >= 0.1, m.group(0)
    assert dur - cpu >= 0.08, f"a waiting finalizer reads as CPU work: {m.group(0)}"
    assert int(m.group(5)) >= 1, m.group(0)


def test_a_waiting_finalizer_reads_as_blocked(lines):
    m = _one_pass(lines, _Sleeper, 0.12)
    _blocked(m)
    assert m.group(1) == "2" and m.group(7) is not None, m.group(0)
    assert int(m.group(9)) >= 1, f"time.sleep is a voluntary switch: {m.group(0)}"


def test_a_computing_finalizer_reads_as_cpu_work(lines):
    m = _one_pass(lines, _Spinner, 0.12)
    dur, cpu = float(m.group(2)), float(m.group(3))
    assert cpu >= 0.1 and cpu <= dur + 0.01, m.group(0)
    assert int(m.group(5)) >= 1, m.group(0)


def _young_has_rusage(m):
    assert m.group(1) == "0", m.group(0)
    assert m.group(7) is not None, f"a long young pass without its rusage: {m.group(0)}"
    assert int(m.group(9)) >= 1, f"time.sleep is a voluntary switch: {m.group(0)}"


def test_a_young_pass_has_its_rusage_and_names_its_thread(lines):
    """v20c: a generation-0 pass (betrieb) names its faults, switches and thread like a generation-2 one."""
    m = _one_pass(lines, _Sleeper, 0.12, gen=0)
    _young_has_rusage(m)
    _blocked(m)
    assert m.group(11) == threading.current_thread().name, m.group(0)


def test_a_pass_in_another_thread_names_that_thread(lines):
    got = []

    def run():
        got.append(_one_pass(lines, _Sleeper, 0.12, gen=0))

    t = threading.Thread(target=run, name="v20c probe thread")
    t.start()
    t.join()
    assert got and got[0].group(11) == "v20c probe thread", lines


def test_mutant_rusage_only_for_generation_2_is_caught(lines):
    """Mutant: v20b's start (the getrusage only when gen == 2) -- the young pass loses its rusage, the check sees it."""
    src = inspect.getsource(common.configure_gc_warning)
    a = "            gc_start_ru[gen] = _gc_thread_rusage()\n"
    assert src.count(a) == 1
    src = src.replace(a, "            if gen == 2:\n                gc_start_ru[gen] = _gc_thread_rusage()\n")
    ns = dict(vars(common))
    exec(compile(textwrap.dedent(src), "v20b_mutant", "exec"), ns)
    m = _one_pass(lines, _Sleeper, 0.12, gen=0, configure=ns["configure_gc_warning"])
    with pytest.raises(AssertionError, match="without its rusage"):
        _young_has_rusage(m)


def test_mutant_wall_clock_as_cpu_time_is_caught(lines, monkeypatch):
    """Mutant: thread_time read from the wall clock -- the waiting finalizer would read as CPU work."""

    class _WallTime:
        thread_time = staticmethod(time.time)

        def __getattr__(self, name):
            return getattr(time, name)

    monkeypatch.setattr(common, "time", _WallTime())
    m = _one_pass(lines, _Sleeper, 0.12)
    with pytest.raises(AssertionError, match="reads as CPU work"):
        _blocked(m)


def test_cost_of_the_clock_per_young_pass():
    """Named, loose bound: two clock reads and one getrusage (v20c: every generation) per pass; a long pass adds the second
    getrusage and the thread's name."""
    gc.collect()
    n0 = len(gc.callbacks)

    def run(n=20000):
        t = time.perf_counter()
        for _ in range(n):
            gc.collect(0)
        return (time.perf_counter() - t) / n

    base = min(run() for _ in range(3))
    common.configure_gc_warning(3600.0)
    try:
        armed = min(run() for _ in range(3))
    finally:
        del gc.callbacks[n0:]
    per_pass_us = (armed - base) * 1e6
    print(f"long-GC callback incl. cpu clock: +{per_pass_us:.2f} us per young pass (base {base * 1e6:.2f} us)")
    assert per_pass_us < 50.0
