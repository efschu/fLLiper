# SPDX-License-Identifier: Apache-2.0
"""formhp-doorspin-1027: the CPU-expert door loses no time to spin / syscall waste.

Pinned here:
  * (1) the pool workers' idle spin is pause-only (no sched_yield; Basalt pool.cpp:144-158) and gives SCHED_FIFO back before
    the condition-variable sleep;
  * (2) a worker that raised itself to SCHED_FIFO KEEPS it across the runs of a decode window: back-to-back runs cost a few
    pthread_setschedparam per worker (``rt_switches``), not two per visit; FIFO is still given back before the sleep, and the
    duty bound (8 ms per 10 ms) now drops it inside the idle spin too; results stay bit-identical;
  * (3) the warm-up's predictor threads do not idle-spin (default ``pred_spin_us=0``, woken per request): under a decode-like
    request cadence they burn a small fraction of the cpu time they burned with the old 2 ms spin, and they still select;
  * (4) the door poller reads the clock once per 64 spin iterations; the in-round deadline still fires, never early.
CPU only, one file, plain pytest (never -n). Synthetic experts and routers, no checkpoint, no GPU.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_door_wp15a import (  # noqa: E402,F401  (the WP15a poller rig + fixtures)
    EXIT_ABORTED_SELF,
    lib as _poller_lib_fixture,
    rigs,
)

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_tier as T  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_door_runtime as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

lib = _poller_lib_fixture
MOE = os.path.join(os.path.dirname(os.path.abspath(k.__file__)))
AVX2_SRC = os.path.join(MOE, "csrc", "formhp_nvfp4_avx2.cpp")
POLLER_SRC = os.path.join(MOE, "formhp_csrc", "formhp_door_poller.cpp")

needs_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, L, E, NCPU, K = 512, 128, 3, 12, 6, 4


def _code(path):
    """The source without // and /* */ comments (the comments may name what the code must not do)."""
    s = open(path).read()
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed, h=H, i=I):
    return k.expert_from_native_projections(proj(i, h, seed), proj(i, h, seed + 1), proj(h, i, seed + 2))


def _cpus(n):
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < n:
        pytest.skip(f"needs {n} allowed cpus, have {len(allowed)}")
    return allowed[:n]


def _tids():
    return [int(t) for t in os.listdir("/proc/self/task")]


def _fifo_threads():
    n = 0
    for t in _tids():
        try:
            n += os.sched_getscheduler(t) == os.SCHED_FIFO
        except OSError:
            pass
    return n


def _cpu_ticks(tid):
    with open(f"/proc/self/task/{tid}/stat") as f:
        rest = f.read().rsplit(")", 1)[1].split()
    return int(rest[11]) + int(rest[12])   # utime + stime (fields 14, 15)


# -- (1) the pool's idle spin --------------------------------------------------------------------------------------------
def test_worker_idle_spin_is_pause_only_and_drops_fifo_before_the_sleep():
    code = _code(AVX2_SRC)
    body = code[code.index("void start(const std::vector<int>& cpus)"):code.index("void quiesce()")]
    assert "_mm_pause()" in body and "futex_sleep(wake, w);" in body           # v100-1224: a futex in the condition variable's place (its broadcast waits for the threads woken before)
    assert "sched_yield" not in body, "the idle spin must not hand the worker's cpu away (Basalt: pause, bounded, then the sleep)"
    assert "rt_tick(" in body                                     # the duty bound is checked inside the spin
    assert body.index("rt_drop();") < body.index("futex_sleep(")  # FIFO is given back BEFORE the sleep
    # a held worker also runs the warm-up job between two runs: its waits and reads keep to the duty bound
    job = code[code.index("void warm_job(int"):code.index("void warm_halt_pred(")]
    pred = code[code.index("bool warm_predict(Warm& w"):code.index("void warm_pred_job(int")]
    assert job.count("rt_tick_now()") == 2 and pred.count("rt_tick_now()") == 1


# -- (2) FIFO held across the runs of a window ---------------------------------------------------------------------------
# Where SCHED_FIFO is not permitted (this rig's desk.service cgroup has no RT budget: EPERM even as root) the scheduler calls
# are faked (formhp_rt_test_fake: they succeed without a syscall) so the hold / drop / duty logic itself is exercised; the
# group's own counters (rt_switches, formhp_group_rt_held) observe it either way, /proc additionally where FIFO is real.
REAL_FIFO = R.probe_sched_fifo(1) == 0


def _held(t):
    L_ = k.lib()
    L_.formhp_group_rt_held.argtypes = [ctypes.c_void_p]
    L_.formhp_group_rt_held.restype = ctypes.c_int
    return int(L_.formhp_group_rt_held(t.group_handle))


@pytest.fixture(scope="module")
def rt_tier():
    if not k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c")
    c = tuple(_cpus(2))
    k.lib().formhp_rt_test_fake(0 if REAL_FIFO else 1)
    try:
        with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0, rt_prio=1)) as t:
            assert t.rt_status["mode"] == "on", t.rt_status["line"]
            big = t.place([expert(40 + 3 * i, 2560, 640) for i in range(3)])
            yield t, big
    finally:
        k.lib().formhp_rt_test_fake(0)


def _runs(t, big, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = [torch.randn(1, 2560, generator=g) for _ in big]
    out = None
    for _ in range(n):
        out = t.run(list(zip(big, xs)))
    return out


def test_fifo_is_held_across_back_to_back_runs_switches_are_few(rt_tier):
    t, big = rt_tier
    t.set_knobs(spin_us=2000)
    _runs(t, big, 5)
    s0 = t.steal_stats()
    _runs(t, big, 80)
    s1 = t.steal_stats()
    visits = s1["rt_visits"] - s0["rt_visits"]
    switches = s1["rt_switches"] - s0["rt_switches"]
    if visits < 20:
        pytest.skip(f"the caller claimed almost every chunk ({visits} worker visits): nothing to measure")
    # before: one raise + one drop per visit (switches == 2 * visits); now raises at the window start, drops at the duty bound /
    # the sleep: a few per worker and 10 ms
    assert switches * 4 <= visits, (switches, visits)
    assert s1["protocol_errors"] == 0


def test_fifo_is_given_back_by_the_duty_bound_in_the_spin_and_before_the_sleep(rt_tier):
    t, big = rt_tier
    time.sleep(0.05)
    base = _fifo_threads()
    assert _held(t) == 0
    try:
        t.set_knobs(spin_us=300_000)   # a spin far longer than the duty window: only the bound can give FIFO back
        held = False
        for _ in range(20):
            v0 = t.steal_stats()["rt_visits"]
            _runs(t, big, 3)
            if _held(t) > 0 and t.steal_stats()["rt_visits"] > v0:
                held = True                      # still FIFO after the run returned: held, not given back per visit
                if REAL_FIFO:
                    assert _fifo_threads() > base
                break
            time.sleep(0.03)
        assert held, "no worker kept SCHED_FIFO after its run"
        sw = t.steal_stats()["rt_switches"]
        time.sleep(0.03)                         # > 8 ms of FIFO in a 10 ms window, the spin (300 ms) still running
        assert _held(t) == 0, "the duty bound did not drop FIFO inside the idle spin"
        assert t.steal_stats()["rt_switches"] > sw
        assert _fifo_threads() == base
    finally:
        t.set_knobs(spin_us=2000)
    _runs(t, big, 3)
    time.sleep(0.05)                             # > spin_us: the workers sleep, and never FIFO
    assert _held(t) == 0 and _fifo_threads() == base
    t.set_knobs(rt_prio=0)
    try:
        v0 = t.steal_stats()["rt_visits"]
        _runs(t, big, 3)
        assert _held(t) == 0 and t.steal_stats()["rt_visits"] == v0
    finally:
        t.set_knobs(rt_prio=1)


def test_results_bit_identical_with_held_fifo_and_without(rt_tier):
    t, big = rt_tier
    a = _runs(t, big, 4, seed=3)
    t.set_knobs(rt_prio=0)
    try:
        b = _runs(t, big, 4, seed=3)
    finally:
        t.set_knobs(rt_prio=1)
    for x, y in zip(a, b):
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))


# -- (3) the predictor threads --------------------------------------------------------------------------------------------
def _routers(seed=7):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(E, H, generator=g).to(torch.bfloat16) for _ in range(L)]


def _rows_table():
    rows = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for r, e in enumerate([(e + l) % E for e in range(NCPU)]):
            rows[l, e] = r
    return rows


def _door(tier, experts):
    d = R.DoorCpuTier.__new__(R.DoorCpuTier)   # the adapter over an existing tier (as test_formhp_cputuer_1027 builds it)
    d._k, d.tier, d.n_layers, d.n_experts = k, tier, L, NCPU
    d._h = k.lib().formhp_tier_adapter_create(tier.group_handle, L, NCPU)
    d._experts, d.warm, d.only_its_rows = {}, None, False
    d.fn_ptr = int(ctypes.cast(k.lib().formhp_door_tier_fn, ctypes.c_void_p).value)
    for l in range(L):
        for r, e in enumerate(experts):
            d.register(l, r, e)
    return d


def _call(d, layer, x, ids, w):
    fn = ctypes.cast(k.lib().formhp_door_tier_fn, R.TIER_FN)
    out = torch.full((x.shape[0], H), float("nan"))
    c = R.TierCall(1, layer, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(),
                   R.Geom(x.shape[0], H, ids.shape[1], 0))
    assert fn(d._h, ctypes.byref(c)) == 0
    return out


def _pred_tids(pc):
    out = []
    for t in _tids():
        try:
            if os.sched_getaffinity(t) in ({c} for c in pc):
                out.append(t)
        except OSError:
            pass
    return out


def _pred_cpu_share(d, pc, seconds=0.4):
    tids = _pred_tids(pc)
    assert len(tids) == len(pc), (tids, pc)
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(2, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.full((2, 2), -1, dtype=torch.int32)
    ids[0, 0] = 1
    w = torch.ones(2, 2)
    time.sleep(0.03)
    c0 = sum(_cpu_ticks(t) for t in tids)
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:   # a decode-like cadence: one request of layer 0 (it launches layer 1's job) per ~0.5 ms
        _call(d, 0, x, ids, w)
        time.sleep(0.0005)
    wall = time.monotonic() - t0
    ticks = sum(_cpu_ticks(t) for t in tids) - c0
    return ticks / os.sysconf("SC_CLK_TCK") / wall / len(tids)


@needs_avx2
def test_predictor_threads_do_not_idle_spin_and_still_select():
    c = _cpus(4)
    allowed = sorted(os.sched_getaffinity(0))
    pc = allowed[4:6] if len(allowed) >= 6 else []
    if not pc:
        pytest.skip("needs 6 allowed cpus (4 workers + 2 predictor threads)")
    ccds = [T.Ccd(0, (c[0], c[1]), (c[0], c[1])), T.Ccd(1, (c[2], c[3]), (c[2], c[3]))]
    with T.CpuTier(ccds=ccds, knobs=dict(hugepages=0)) as tier:
        experts = tier.place([expert(10 * i) for i in range(NCPU)])
        d = _door(tier, experts)
        L_ = k.lib()
        try:
            st = d.warm_install(_routers(), _rows_table(), topk=K, max_sel=3, pred_cpus=pc)
            assert st["mode"] == "on", st
            assert "pred_spin_us=0 (woken per request, no idle spin)" in st["line"]
            assert L_.formhp_warm_pred_spin(d._h, -1) == 0                  # default: no idle spin
            assert L_.formhp_warm_set_ctl(d._h, 0, 24, 8, 10) == 0          # always on: every request launches a job
            assert L_.formhp_warm_reset_stats(d._h) == 0
            share0 = _pred_cpu_share(d, pc)
            s = d.warm_stats()
            assert s["pred_jobs"] > 50 and s["pred_jobs"] == s["jobs"]
            assert s["sel_run_end"] > 0                                      # woken jobs still select
            # the old behaviour as the control: the pool default 2 ms spin -> the predictor threads never sleep at this cadence
            assert L_.formhp_warm_pred_spin(d._h, 2000) == 0
            assert L_.formhp_warm_pred_spin(d._h, -1) == 2000
            share_spin = _pred_cpu_share(d, pc)
            assert L_.formhp_warm_pred_spin(d._h, 0) == 2000
            assert share0 < 0.35, (share0, share_spin)
            assert share_spin > 0.6, (share0, share_spin)                   # the instrument sees the spin it is meant to catch
        finally:
            L_.formhp_tier_adapter_destroy(d._h)
            d._h, d.warm = None, None


# -- (4) the door poller's clock ------------------------------------------------------------------------------------------
def test_poller_reads_the_clock_once_per_64_iterations():
    code = _code(POLLER_SRC)
    poller = code[code.index("struct FormhpPoller {"):]
    relax = poller[poller.index("auto relax = [&]()"):poller.index("const uint64_t t_wait")]
    assert "(clk_n++ & 63u) == 0" in relax
    sample = relax[relax.index("if (sample) {"):relax.index("const uint64_t t = clk_t;")]
    assert relax.count("now_ns()") == sample.count("now_ns()") == 1, "the clock is read only on a sampling iteration"
    assert "clk_n = 0;" in relax[relax.index("sleep_ns(cfg.sleep_ns)"):]   # after a nap the next relax reads it at once
    call = poller[poller.index("formhp_spin_wait(load_word"):]
    assert call[: call.index(";")].count("wait_clock") == 1                 # the deadline check uses the same sampled clock


def test_in_round_deadline_still_fires_on_a_pinned_hot_spinning_poller(lib, rigs):
    allowed = sorted(os.sched_getaffinity(0))
    r = rigs(lpr=2, cpus=[allowed[-1]], deadline_req_ns=20_000_000).start()   # pinned: the in-round spin never naps
    r.p_publish(1, 1)
    assert r.p_wait_done(1)[0] == D.WAIT_OK
    s = r.wait_exit(3.0)
    assert s.outcome == EXIT_ABORTED_SELF and s.abort_reason == D.C["FORMHP_ABORT_DEADLINE_REQ"]
    el = r.diag(D.DIAG_ELAPSED_NS)
    assert 20_000_000 <= el < 120_000_000, el   # never early; late by at most the sampling stride (+ scheduling noise)
    assert r.diag(D.DIAG_BEAT) > 0
