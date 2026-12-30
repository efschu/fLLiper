# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CPU-WARM where the CPU holds no expert, and a wake-up of the CPU tier's threads that waits for nobody.

Device 24.12.2026 (Qwen, 7a43071145, one session, no expert on the CPU): of 169 windows of the 5090's clock 41 had a put that waited 1 - 15 ms for the host's word about the layer before; 36 of
them among the 95 windows in which the warm-up ran 1000 jobs or more, one among the 44 without a job. The jobs can read nothing ahead there (cpu_items = 0), but each one wakes the predictor's
threads, and the condition variable that woke them held the door's poller until the threads of the launch before had run."""

from __future__ import annotations

import ctypes
import os
import resource
import subprocess
import sys
import time

import pytest
import torch

import test_formhp_cputuer_1027 as ct
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_cpu_warm as CW
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")


@pytest.fixture()
def warm():
    """A door over a real tier with the warm-up always on; ``rows``: the table the swap cascade edits in place."""
    with T.CpuTier(ccds=ct.two_ccds(), knobs=dict(hugepages=0)) as t:
        ex = t.place([ct.expert(10 * i) for i in range(ct.NCPU)])
        d, rows = ct.door(t, ex), ct.rows_table()
        st = d.warm_install(ct.routers(), rows, topk=ct.K, max_sel=3, pred_cpus=ct.pred_cpus())
        assert st["mode"] == "on", st
        assert k.lib().formhp_warm_set_ctl(d._h, 0, 24, 8, 10) == 0
        yield d, rows
        ct.drop(d)


def request(n=3, cpu=False):
    x = (torch.randn(n, ct.H, generator=torch.Generator().manual_seed(5)) * 0.5).to(torch.bfloat16)
    ids = torch.full((n, 2), -1, dtype=torch.int32)
    if cpu:
        ids[0, 0] = 1
    return x, ids, torch.ones(n, 2)


def launched(d, layer, **kw):
    a = d.warm_stats()
    out = ct.call(d, layer, *request(**kw))
    b = d.warm_stats()
    return int(b["jobs"] - a["jobs"]), int(b["none_on_cpu"] - a["none_on_cpu"]), out


@pytest.mark.parametrize("cpu", [False, True])
def test_no_job_for_a_layer_without_an_expert_on_the_cpu(warm, cpu):
    d, rows = warm
    n, none, out = launched(d, 0, cpu=cpu)
    assert (n, none) == (1, 0), "layer 1 has six experts on the CPU"
    rows[1, :] = -1                                                       # the exchange took them all to the cards
    n, none, same = launched(d, 0, cpu=cpu)
    assert (n, none) == (0, 1)
    assert torch.equal(ct.bits(out), ct.bits(same)), "the request's own answer does not hang on it"
    assert launched(d, 1, cpu=cpu)[:2] == (1, 0), "layer 2 still has some"


@pytest.mark.parametrize("expert", [0, 7, 8, ct.E - 1])
def test_one_expert_on_the_cpu_is_enough(warm, expert):
    d, rows = warm
    rows[1, :] = -1
    assert launched(d, 0)[:2] == (0, 1)
    rows[1, expert] = 2                                                   # (in place, as the cascade does it)
    assert launched(d, 0)[:2] == (1, 0)
    rows[1, expert] = 0
    assert launched(d, 0)[:2] == (1, 0), "row 0 is a row"


def test_the_line_says_how_many_were_left_out(warm):
    d, rows = warm
    a = d.warm_stats()
    rows[1, :] = -1
    for _ in range(5):
        ct.call(d, 0, *request())
    assert "jobs=0 skip_busy=0 none_on_cpu=5 " in CW.interval_line(a, d.warm_stats())


def test_the_poller_never_sleeps_when_it_wakes_the_predictor(warm):
    """The predictor's two threads share their cpus with a stranger that never rests. The launching thread may not go to sleep for them: its voluntary context switches are counted, not a time."""
    cpus = ct.pred_cpus()
    if not cpus:
        pytest.skip("needs six allowed cpus")
    d, _rows = warm
    strangers = [subprocess.Popen([sys.executable, "-c", f"import os\nos.sched_setaffinity(0, {{{c}}})\nwhile True: pass"]) for c in cpus]
    try:
        time.sleep(0.3)
        args = request(1)
        ct.call(d, 0, *args)
        jobs, before = d.warm_stats()["jobs"], resource.getrusage(resource.RUSAGE_THREAD).ru_nvcsw
        due = time.perf_counter_ns()
        for i in range(4000):
            ct.call(d, i % 2, *args)
            due = max(due + 200_000, time.perf_counter_ns())
            while time.perf_counter_ns() < due:
                pass
        slept = resource.getrusage(resource.RUSAGE_THREAD).ru_nvcsw - before
        assert d.warm_stats()["jobs"] - jobs > 3000, "the predictor was woken"
        assert slept <= 4, f"the launching thread went to sleep {slept} times in 4000 launches"
    finally:
        for p in strangers:
            p.kill()
            p.wait()


def runs(steal, nap_ns, n):
    """Threads that sleep at once between two runs (no idle spin); without the stealing run every one of them has to come, or the run never ends. ``nap_ns``: how long each dawdles between "nothing to
    do" and its sleep, so that the next run is published in between."""
    k.lib().formhp_pool_test_nap(ctypes.c_uint64(nap_ns))
    with T.CpuTier(ccds=ct.two_ccds(), knobs=dict(hugepages=0, spin_us=0, steal=steal)) as t:
        ex = t.place([ct.expert(10 * i) for i in range(ct.NCPU)])
        d = ct.door(t, ex)
        args = request(2, cpu=True)
        want = ct.call(d, 0, *args)
        for i in range(n):
            out = ct.call(d, 0, *args)
            assert i % 100 or torch.equal(ct.bits(out), ct.bits(want))
        ct.drop(d)
        k.lib().formhp_pool_test_nap(ctypes.c_uint64(0))
    print("all", n, "runs came back", flush=True)


@pytest.mark.parametrize("steal, nap_ns, n", [(0, 0, 4000), (1, 0, 4000), (0, 300_000, 300)])
def test_no_wake_up_is_lost(steal, nap_ns, n):
    """In a process of its own: a lost wake-up is a run that never ends."""
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), str(steal), str(nap_ns), str(n)], capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        r = None
    assert r is not None, "a run of the CPU tier waits for a thread that sleeps on"
    assert r.returncode == 0 and "runs came back" in r.stdout, (r.returncode, r.stderr[-800:])


if __name__ == "__main__":
    runs(*(int(a) for a in sys.argv[1:4]))
