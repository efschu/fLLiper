# SPDX-License-Identifier: Apache-2.0
"""formhp-cpucost-1026: the door request body (``tier_run``) with persistent scratch and ONE prepared activation per touched
row, the RT-in-run workers (SCHED_FIFO only while a worker computes chunks, boot self-test + FORMHP-CPU-RT line + CFS
fallback), and the GRAPHCLOCK ``door_rt_workers`` field.

Pinned here:
  * a request whose rows each route to ONE CPU expert with weight 1.0 returns, row for row, BIT-identical results to the
    group run of that expert on exactly those rows (the per-row activation is the one the old per-item gather quantised);
  * rows that share a token across experts combine like the fp32 reference, rows without a CPU entry are 0;
  * an error (id range / missing expert) leaves the output zeroed AND the scratch clean: the next request is right;
  * scratch reuse across changing shapes (rows, top-k, table size) gives the same bits as a fresh adapter;
  * RT knob: default ON (env 1), the self-test result is one of on / fallback / off and names itself in one log line,
    runs stay bit-identical whatever the mode, ``steal_stats`` carries ``rt_visits`` / ``rt_refused_errno``.
CPU only, one file, plain pytest (never -n). Synthetic experts, no checkpoint.
"""

from __future__ import annotations

import ctypes
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, E = 512, 128, 10


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed):
    return k.expert_from_native_projections(proj(I, H, seed), proj(I, H, seed + 1), proj(H, I, seed + 2))


def _cpus():
    allowed = sorted(os.sched_getaffinity(0))
    return tuple(allowed[:2])


@pytest.fixture(scope="module")
def tier():
    c = _cpus()
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
        yield t


@pytest.fixture(scope="module")
def experts(tier):
    return tier.place([expert(10 * i) for i in range(E)])


def refs_of(experts):
    refs = (k.ExpertRef * len(experts))()
    for i, p in enumerate(experts):
        refs[i].gu, refs[i].down = p.gu.data_ptr(), p.down.data_ptr()
        refs[i].sg, refs[i].su, refs[i].sd, refs[i].n_embd, refs[i].n_ff = p.sg, p.su, p.sd, p.n_embd, p.n_ff
    return refs


def run_refs(tier, refs, x, ids, w, st=None):
    out = torch.full((x.shape[0], H), float("nan"), dtype=torch.float32)
    call = R.TierCall(1, 0, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(),
                      R.Geom(x.shape[0], H, ids.shape[1], 0))
    rc = k.lib().formhp_tier_run_refs(tier.group_handle, refs, len(refs), ctypes.byref(call), st)
    return rc, out


def bits(t):
    return t.contiguous().view(torch.int32)


def test_one_expert_per_row_is_bit_identical_to_the_group_run_on_those_rows(tier, experts):
    g = torch.Generator().manual_seed(1)
    n, K = 7, 4
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
    route = [3, 5, 3, 1, 5, 3, 1]                  # expert per row; slot j varies so the column position is irrelevant
    ids = torch.full((n, K), -1, dtype=torch.int32)
    for r, e in enumerate(route):
        ids[r, r % K] = e
    w = torch.ones(n, K)
    rc, out = run_refs(tier, refs_of(experts), x, ids, w)
    assert rc == 0
    for e in sorted(set(route)):
        rows = [r for r, v in enumerate(route) if v == e]
        ref = tier.run([(experts[e], x[rows].to(torch.float32))])[0]
        assert torch.equal(bits(out[rows]), bits(ref)), f"expert {e} rows {rows}"


def test_shared_tokens_combine_like_fp32_and_uncovered_rows_are_zero(tier, experts):
    g = torch.Generator().manual_seed(2)
    n, K = 6, 6
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.full((n, K), -1, dtype=torch.int32)
    ids[0, 0], ids[0, 3], ids[0, 5] = 2, 7, 4      # one row, three CPU experts
    ids[1, 1], ids[1, 2] = 7, 2
    ids[3, 4] = 9                                   # rows 2, 4, 5 have no CPU entry
    w = torch.rand(n, K, generator=g)
    rc, out = run_refs(tier, refs_of(experts), x, ids, w)
    assert rc == 0
    for r in (2, 4, 5):
        assert torch.equal(out[r], torch.zeros(H)), "a row without a CPU expert must be written 0"
    for r in (0, 1, 3):
        ref = torch.zeros(H)
        for j in range(K):
            e = int(ids[r, j])
            if e >= 0:
                ref += float(w[r, j]) * tier.run([(experts[e], x[r : r + 1].to(torch.float32))])[0][0]
        torch.testing.assert_close(out[r], ref, rtol=2e-6, atol=1e-6)


def test_an_error_zeroes_the_output_and_leaves_the_scratch_clean(tier, experts):
    refs = refs_of(experts)
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
    ok_ids = torch.tensor([[4, -1], [6, 4], [-1, 6]], dtype=torch.int32)
    w = torch.rand(3, 2, generator=g)
    rc0, good = run_refs(tier, refs, x, ok_ids, w)
    assert rc0 == 0
    bad_range = torch.tensor([[4, -1], [6, E + 3], [-1, 6]], dtype=torch.int32)   # 4 and 6 were already entered
    rc, out = run_refs(tier, refs, x, bad_range, w)
    assert rc == k.lib().formhp_tier_err_code(2) and torch.equal(out, torch.zeros_like(out))
    holes = refs_of(experts)
    holes[6].gu = None                              # absent expert
    rc, out = run_refs(tier, holes, x, ok_ids, w)
    assert rc == k.lib().formhp_tier_err_code(3) and torch.equal(out, torch.zeros_like(out))
    rc2, again = run_refs(tier, refs, x, ok_ids, w)
    assert rc2 == 0 and torch.equal(bits(again), bits(good)), "a failed request must not leave entries in the expert table"


def test_scratch_reuse_across_shapes_matches_a_fresh_adapter(tier, experts):
    refs = refs_of(experts)
    g = torch.Generator().manual_seed(4)
    shapes = [(8, 10), (1, 1), (5, 3), (8, 10), (2, 6)]
    cases = []
    for n, K in shapes:
        x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
        ids = torch.full((n, K), -1, dtype=torch.int32)
        for r in range(n):
            for j, e in enumerate(torch.randperm(E, generator=g)[: min(K, 1 + r % 3)].tolist()):
                ids[r, j] = e
        cases.append((x, ids, torch.rand(n, K, generator=g)))
    first = [run_refs(tier, refs, *c)[1] for c in cases]
    # the door adapter (its own scratch) on the same requests, in reverse order
    L = k.lib()
    h = L.formhp_tier_adapter_create(tier.group_handle, 1, E)
    try:
        for i in range(E):
            assert L.formhp_tier_adapter_register(h, 0, i, ctypes.byref(refs[i])) == 0
        fn = ctypes.cast(L.formhp_door_tier_fn, R.TIER_FN)
        for (x, ids, w), ref in reversed(list(zip(cases, first))):
            out = torch.empty(x.shape[0], H)
            call = R.TierCall(9, 0, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(),
                              R.Geom(x.shape[0], H, ids.shape[1], 0))
            assert fn(h, ctypes.byref(call)) == 0
            assert torch.equal(bits(out), bits(ref))
    finally:
        L.formhp_tier_adapter_destroy(h)


def test_rt_knob_default_on_and_the_self_test_names_its_mode(caplog):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CPU_RT_PRIO.get() == 1, "new feature default ON"
    assert T.CpuTier.default_knobs()["rt_prio"] == 1
    c = _cpus()
    with caplog.at_level(logging.INFO, logger=T.__name__):
        with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
            st = t.rt_status
            assert st["mode"] in ("on", "fallback") and st["threads"] == len(c)
            assert (st["mode"] == "on") == (st["raised"] > 0)
            if st["mode"] == "fallback":
                assert st["errnos"] or st["unpinned"] == len(c)
            lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CPU-RT")]
            assert lines and lines[-1] == st["line"]
            assert ("fallback=cfs" in st["line"]) == (st["mode"] == "fallback")
            t.set_knobs(rt_prio=0)
            assert t.rt_status["mode"] == "off" and "FLLIPER_FORMHP_CPU_RT_PRIO=0" in t.rt_status["line"]
            ss = t.steal_stats()
            assert {"rt_visits", "rt_refused_errno", "rt_duty_skips", "protocol_errors"} <= set(ss)


def test_runs_are_bit_identical_with_rt_on_and_off(experts):
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(5, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([[1, 2, -1], [2, -1, 8], [-1, 8, 1], [3, -1, -1], [1, 3, 2]], dtype=torch.int32)
    w = torch.rand(5, 3, generator=g)
    c = _cpus()
    outs = []
    for prio in (1, 0):
        with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0, rt_prio=prio)) as t:
            outs.append([run_refs(t, refs_of(experts), x, ids, w)[1] for _ in range(3)])
            ss = t.steal_stats()
            if t.rt_status["mode"] == "fallback":
                assert ss["rt_visits"] == 0 and ss["rt_refused_errno"] != 0
            if prio == 0:
                assert ss["rt_visits"] == 0
    for a, b in zip(outs[0], outs[1]):
        assert torch.equal(bits(a), bits(b))


def test_rt_selftest_reports_each_thread():
    c = _cpus()
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0, rt_prio=0)) as t:
        buf = (ctypes.c_int * 8)()
        n = k.lib().formhp_group_rt_selftest(t.group_handle, 1, buf, 8)
        assert n == len(c)
        assert all(v in (0, 1) or v < 0 for v in list(buf)[:n])
        n0 = k.lib().formhp_group_rt_selftest(t.group_handle, 0, buf, 8)
        assert n0 == len(c) and list(buf)[:n0] == [0] * n0     # prio 0: nobody is raised


def test_graphclock_names_the_rt_workers_per_run():
    from types import SimpleNamespace

    from flliper.srt import formhp_graphclock as gc

    c = _cpus()
    s = SimpleNamespace(served=7)
    x = SimpleNamespace(tier_ns_sum=70, tier_ns_max=20, gaps_gt_1ms=0)
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
        rt = SimpleNamespace(status=lambda i: s, status_ex=lambda i: x, tiers=[SimpleNamespace(tier=t)])
        got = gc.door_stats_reader(rt)()
    assert len(got) == 15 and got[10] >= 0   # formhp-winfix-1102: three more counters follow rt_visits; cpu-input-1228: one more


# ---------------------------------------------------------------------------------------------------------------------
# the door adapter's per-request cost histogram -> fixed + per expert (median / mean), FORMHP-GRAPHCLOCK door_cost_*
# ---------------------------------------------------------------------------------------------------------------------
def test_cost_fit_recovers_a_linear_request_cost():
    import numpy as np

    hist = np.zeros((R.COST_N, R.COST_BINS), dtype=np.int64)
    sums = np.zeros(R.COST_N, dtype=np.int64)

    def put(n, us, count):
        b = 1 + int(np.log2(us) * R.COST_BINS_PER_OCTAVE)   # the C cost_bin
        hist[n, b] += count
        sums[n] += int(us * 1e3) * count

    for n in (1, 2, 4, 6, 8):
        put(n, 12 + 70 * n, 50)
        put(n, 9000, 2)                                   # a tail: moves the mean, not the median
    put(16, 5000, 30)                                     # 16+ row: no exact n, left out
    fit = R.cost_fit(hist, sums)
    assert fit is not None and fit["n_min"] == 1 and fit["n_max"] == 8 and fit["requests"] == 5 * 52
    assert abs(fit["per_expert_med_us"] - 70) < 70 * 0.06 and abs(fit["fixed_med_us"] - 12) < 25
    assert fit["fixed_mean_us"] > fit["fixed_med_us"] + 200, "the tail lands in the mean fit only"
    one = np.zeros_like(hist)
    one[3, 40] = 10
    assert R.cost_fit(one, sums * 0) is None, "one expert count cannot separate fixed from per expert"


def test_door_adapter_histogram_counts_requests_by_distinct_experts(tier, experts):
    from types import SimpleNamespace

    from flliper.srt import formhp_graphclock as gc

    refs = refs_of(experts)
    L = k.lib()
    dt = R.DoorCpuTier.__new__(R.DoorCpuTier)     # the real adapter on the module tier (no second CpuTier)
    dt._k, dt.tier, dt.n_layers, dt.n_experts = k, tier, 1, E
    dt._h = L.formhp_tier_adapter_create(tier.group_handle, 1, E)
    dt._experts = {}
    try:
        for i in range(E):
            assert L.formhp_tier_adapter_register(dt._h, 0, i, ctypes.byref(refs[i])) == 0
        fn = ctypes.cast(L.formhp_door_tier_fn, R.TIER_FN)
        h0, s0 = dt.cost_hist()
        g = torch.Generator().manual_seed(6)
        want, w = {}, torch.rand(4, 4)
        for q in range(30):
            n_exp = 1 + q % 3
            x = (torch.randn(4, H, generator=g) * 0.5).to(torch.bfloat16)
            ids = torch.full((4, 4), -1, dtype=torch.int32)
            for j, e in enumerate(torch.randperm(E, generator=g)[:n_exp].tolist()):
                ids[j % 4, j // 4] = e
            out = torch.empty(4, H)
            call = R.TierCall(q + 1, 0, 4, x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr(),
                              R.Geom(4, H, 4, 0))
            assert fn(dt._h, ctypes.byref(call)) == 0
            want[n_exp] = want.get(n_exp, 0) + 1
        empty = torch.full((4, 4), -1, dtype=torch.int32)
        call = R.TierCall(99, 0, 4, x.data_ptr(), empty.data_ptr(), w.data_ptr(), out.data_ptr(), R.Geom(4, H, 4, 0))
        assert fn(dt._h, ctypes.byref(call)) == 0     # an empty request is not a cost point
        h1, s1 = dt.cost_hist()
        d = h1 - h0
        assert {n: int(d[n].sum()) for n in range(R.COST_N) if d[n].sum()} == want
        assert all(int((s1 - s0)[n]) > 0 for n in want)
        fit = R.cost_fit(d, s1 - s0)
        assert fit is not None and fit["requests"] == 30 and fit["n_min"] == 1 and fit["n_max"] == 3
        # FORMHP-GRAPHCLOCK: the reader carries .cost, the clock prints the interval fit
        rt = SimpleNamespace(status=lambda i: SimpleNamespace(served=0),
                             status_ex=lambda i: SimpleNamespace(tier_ns_sum=0, tier_ns_max=0, gaps_gt_1ms=0), tiers=[dt])
        reader = gc.door_stats_reader(rt)
        assert reader.cost() is not None
        clock = gc.FormhpGraphClock(4, "cpu", door_stats=reader, emit=lambda s: None)
        for q in range(12):
            ids = torch.full((4, 4), -1, dtype=torch.int32)
            for j in range(1 + q % 2):
                ids[j, 0] = (q + 3 * j) % E
            call = R.TierCall(200 + q, 0, 4, x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr(),
                              R.Geom(4, H, 4, 0))
            assert fn(dt._h, ctypes.byref(call)) == 0
        part = clock._cost_part()
        assert part.startswith("door_cost_med_us=") and "/expert door_cost_mean_us=" in part and "door_cost_reqs=12" in part
    finally:
        L.formhp_tier_adapter_destroy(dt._h)
