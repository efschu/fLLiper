# SPDX-License-Identifier: Apache-2.0
"""formhp-cputuer-1027: the CPU tier off the decode window's critical path -- warm-up timing and read placement.

Pinned here:
  * the stealing run with ONE QUEUE PER POOL (each pool claims the rows pool_bounds gives it first, steals afterwards) is
    bit-identical to the single-pool run and to the fused static-slice run, with two pools, a parked pool and the door body;
  * the warm-up job of layer l+1 is launched at the ENTRY of layer l's request: with predictor threads its selection is made
    while the request computes (pred_jobs == jobs) and the request of layer l+1 counts the read expert as a hit;
  * split read = each pool reads exactly the rows it computes: a job reads every selected expert's bytes ONCE over all pools
    (per_ccd: once PER pool);
  * results stay bit-identical with predictor threads, two pools and split reads under back-to-back requests (jobs halted
    mid-way, two job slots alternating, no participant left inside, the group still runs);
  * the predictor cpu choice: free SMT siblings of the worker CCDs, never a worker or the poller's cpu, round-robin over CCDs;
  * env default ON (4 predictor threads); the interval line names pred_threads / read_mode / sel_by_run_end.
CPU only, one file, plain pytest (never -n). Synthetic experts and routers, no checkpoint, no GPU.
"""

from __future__ import annotations

import ctypes
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_cpu_warm as CW
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, L, E, NCPU, K = 512, 128, 3, 12, 6, 4


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed, h=H, i=I):
    return k.expert_from_native_projections(proj(i, h, seed), proj(i, h, seed + 1), proj(h, i, seed + 2))


def bits(t):
    return t.contiguous().view(torch.int32)


def _cpus(n):
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < n:
        pytest.skip(f"needs {n} allowed cpus, have {len(allowed)}")
    return allowed[:n]


def two_ccds():
    c = _cpus(4)
    return [T.Ccd(0, (c[0], c[1]), (c[0], c[1])), T.Ccd(1, (c[2], c[3]), (c[2], c[3]))]


def pred_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    return allowed[4:6] if len(allowed) >= 6 else []


def routers(seed=7):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(E, H, generator=g).to(torch.bfloat16) for _ in range(L)]


def rows_table():
    rows = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for r, e in enumerate([(e + l) % E for e in range(NCPU)]):
            rows[l, e] = r
    return rows


def door(tier, experts):
    d = R.DoorCpuTier.__new__(R.DoorCpuTier)   # the adapter over an existing tier (close() would close the tier: not used)
    d._k, d.tier, d.n_layers, d.n_experts = k, tier, L, NCPU
    d._h = k.lib().formhp_tier_adapter_create(tier.group_handle, L, NCPU)
    d._experts, d.warm, d.only_its_rows = {}, None, False
    d.fn_ptr = int(ctypes.cast(k.lib().formhp_door_tier_fn, ctypes.c_void_p).value)
    for l in range(L):
        for r, e in enumerate(experts):
            d.register(l, r, e)
    return d


def drop(d):
    k.lib().formhp_tier_adapter_destroy(d._h)
    d._h, d.warm = None, None


def call(d, layer, x, ids, w):
    fn = ctypes.cast(k.lib().formhp_door_tier_fn, R.TIER_FN)
    out = torch.full((x.shape[0], H), float("nan"))
    c = R.TierCall(1, layer, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(),
                   R.Geom(x.shape[0], H, ids.shape[1], 0))
    assert fn(d._h, ctypes.byref(c)) == 0
    return out


def expected_selection(d, layer, x, rows, max_sel):
    lg = torch.empty(x.shape[0], E)
    assert k.lib().formhp_warm_logits(d._h, layer, x.data_ptr(), x.shape[0], lg.data_ptr()) == 0
    score = np.zeros(E)
    for t in range(x.shape[0]):
        v, idx = lg[t].topk(K)
        w = torch.exp(v - v[0])
        w = w / w.sum()
        for j in range(K):
            if rows[layer, int(idx[j])] >= 0:
                score[int(idx[j])] += float(w[j])
    order = [e for e in np.argsort(-score, kind="stable") if score[e] > 0][:max_sel]
    return [int(rows[layer, e]) for e in order]


@pytest.fixture(scope="module")
def placed2():
    with T.CpuTier(ccds=two_ccds(), knobs=dict(hugepages=0)) as t:
        yield t, t.place([expert(10 * i) for i in range(NCPU)])


# -- the stealing run with one queue per pool ------------------------------------------------------------------------
@pytest.mark.parametrize("nt", [1, 3, 8])
def test_per_pool_queues_are_bit_identical_to_one_pool_and_to_fused(nt):
    big = [expert(100 + 3 * i, 2560, 640) for i in range(3)]
    g = torch.Generator().manual_seed(nt)
    xs = [torch.randn(nt, 2560, generator=g) for _ in big]
    c = _cpus(4)
    with T.CpuTier(ccds=[T.Ccd(0, tuple(c[:4]), tuple(c[:4]))], knobs=dict(hugepages=0)) as one, \
            T.CpuTier(ccds=two_ccds(), knobs=dict(hugepages=0)) as two:
        e1, e2 = one.place(big), two.place(big)
        ref = one.run(list(zip(e1, xs)))
        got = two.run(list(zip(e2, xs)))
        two.set_knobs(steal=0)
        fused = two.run(list(zip(e2, xs)))
        two.set_knobs(steal=1)
        for a, b, f in zip(ref, got, fused):
            assert torch.equal(bits(a), bits(b)) and torch.equal(bits(a), bits(f))
        st = two.steal_stats()
        assert st["protocol_errors"] == 0 and st["runs"] >= 1


def test_per_pool_queues_with_a_parked_pool_and_odd_capacity():
    big = [expert(200 + 3 * i, 2560, 640) for i in range(2)]
    x = [torch.randn(2, 2560) for _ in big]
    with T.CpuTier(ccds=two_ccds(), knobs=dict(hugepages=0)) as t:
        ex = t.place(big)
        ref = t.run(list(zip(ex, x)))
        t.set_active_ccds((0,))   # CCD1 parked: its queue owns no rows, nothing is published to it
        a = t.run(list(zip(ex, x)))
        k.lib().formhp_group_set_capacity(t.group_handle, (ctypes.c_double * 2)(3.0, 1.0))   # uneven split of the rows
        b = t.run(list(zip(ex, x)))
        for r, p, q in zip(ref, a, b):
            assert torch.equal(bits(r), bits(p)) and torch.equal(bits(r), bits(q))
        assert t.steal_stats()["protocol_errors"] == 0


# -- the warm-up launched at the request's entry ---------------------------------------------------------------------
def test_predictor_threads_select_while_the_request_runs_and_the_hit_counts(placed2):
    tier, experts = placed2
    pc = pred_cpus()
    if not pc:
        pytest.skip("needs 6 allowed cpus (4 workers + 2 predictor threads)")
    d = door(tier, experts)
    try:
        rows = rows_table()
        st = d.warm_install(routers(), rows, topk=K, max_sel=3, pred_cpus=pc)
        assert st["mode"] == "on", st
        assert f"pred_threads={len(pc)} pred_cpus={pc}" in st["line"]
        g = torch.Generator().manual_seed(11)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        want = expected_selection(d, 1, x, rows, 3)
        assert want
        ids0 = torch.full((3, 2), -1, dtype=torch.int32)
        ids0[0, 0] = 0
        call(d, 0, x, ids0, torch.ones(3, 2))
        time.sleep(0.3)
        other = next(r for r in range(NCPU) if r not in want)
        ids1 = torch.full((3, 2), -1, dtype=torch.int32)
        ids1[0, 0], ids1[1, 1] = want[0], other
        call(d, 1, x, ids1, torch.ones(3, 2))
        s = d.warm_stats()
        assert s["pred_threads"] == len(pc)
        assert s["jobs"] == 2 and s["pred_jobs"] == 2   # both jobs went to the predictor threads at the request's entry
        assert s["warm_reqs"] == 1 and s["hit_full"] == 1 and s["miss"] == 1
        assert s["sel"] == len(want)
    finally:
        drop(d)


def test_recency_fills_free_places_after_the_router_and_counts_its_hits(placed2):
    tier, experts = placed2
    d = door(tier, experts)
    try:
        rows = rows_table()
        assert d.warm_install(routers(), rows, topk=K, max_sel=CW.MAX_SEL, pred_cpus=pred_cpus(), selftest=False)["mode"] == "on"
        for seed in range(40):
            x = (torch.randn(1, H, generator=torch.Generator().manual_seed(seed)) * 0.5).to(torch.bfloat16)
            want = expected_selection(d, 1, x, rows, E)
            others = [r for r in range(NCPU) if r not in want]
            if want and others:
                break
        else:
            pytest.skip("no seed with a predicted and an unpredicted CPU row")
        lib = k.lib()
        assert lib.formhp_warm_reset_stats(d._h) == 0
        a_row = others[0]
        ids = torch.full((1, 2), -1, dtype=torch.int32)
        ids[0, 0] = a_row
        call(d, 1, x, ids, torch.ones(1, 2))        # layer 1 requests a_row: it becomes layer 1's recent list
        ids0 = torch.full((1, 2), -1, dtype=torch.int32)
        call(d, 0, x, ids0, torch.ones(1, 2))       # launches layer 1's job: the router's picks, then a_row from the recent list
        time.sleep(0.3)
        call(d, 1, x, ids, torch.ones(1, 2))        # a_row again
        s = d.warm_stats()
        assert s["recent_sel"] == 1 and s["recent_hit"] == 1 and s["hit_full"] == 1 and s["miss"] == 0
        assert s["recur"] == 1                      # a_row was in layer 1's previous request
        assert s["sel"] == len(want) + 1            # the router's picks first, the recency pick after them
    finally:
        drop(d)


def test_split_reads_every_selected_byte_once_per_job_per_ccd_twice(placed2):
    tier, experts = placed2
    d = door(tier, experts)
    try:
        rows = rows_table()
        assert d.warm_install(routers(), rows, topk=K, max_sel=3, pred_cpus=pred_cpus(), selftest=False)["mode"] == "on"
        lib = k.lib()
        x = (torch.randn(4, H, generator=torch.Generator().manual_seed(3)) * 0.5).to(torch.bfloat16)
        eb = experts[0].gu.numel() + experts[0].down.numel()
        got = {}
        for split in (1, 0):
            assert lib.formhp_warm_set_split(d._h, split) == 0
            buf = (ctypes.c_double * (7 + CW.MAX_SEL))()
            n = lib.formhp_warm_selftest(d._h, 1, x.data_ptr(), 4, 2_000_000_000, buf, len(buf))
            assert n >= 7 and buf[0] == 1 and buf[3] > 0 and buf[6] == 0, list(buf)[:n]
            got[split] = (int(buf[1]), buf[4])
        nsel, b_split = got[1]
        nsel0, b_ccd = got[0]
        assert nsel == nsel0 >= 1
        assert b_split == pytest.approx(nsel * eb, rel=0.02)      # once over both pools
        assert b_ccd == pytest.approx(2 * nsel * eb, rel=0.02)    # once per pool
        s = d.warm_stats()
        assert s["split"] == 0   # the gauge follows the last set
    finally:
        drop(d)


def test_bit_identical_with_predictor_two_pools_and_split_under_back_to_back_halts(placed2):
    tier, experts = placed2
    plain, warm = door(tier, experts), door(tier, experts)
    try:
        assert warm.warm_install(routers(), rows_table(), topk=K, max_sel=CW.MAX_SEL, pred_cpus=pred_cpus())["mode"] == "on"
        for split in (1, 0):
            assert k.lib().formhp_warm_set_split(warm._h, split) == 0
            g = torch.Generator().manual_seed(5 + split)
            for i in range(240):
                n = 1 + i % 8
                x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
                ids = torch.full((n, K), -1, dtype=torch.int32)
                for r in range(n):
                    for j, e in enumerate(torch.randperm(NCPU, generator=g)[: (i + r) % 4].tolist()):
                        ids[r, j] = e
                w = torch.rand(n, K, generator=g)
                a = call(plain, i % L, x, ids, w)
                b = call(warm, i % L, x, ids, w)   # halts the previous job, launches the next one at the entry, no sleep
                assert torch.equal(bits(a), bits(b)), f"split={split} request {i}"
        s = warm.warm_stats()
        assert s["jobs"] > 0 and s["rn"] > 0
        assert k.lib().formhp_warm_halt(warm._h) == 0   # every participant of both slots leaves
    finally:
        drop(plain)
        drop(warm)
    assert tier.run([(experts[0], torch.randn(1, H))])[0].shape == (1, H)   # the group still runs (no participant stuck)


def test_reconfiguring_the_predictor_and_freeing_never_hang(placed2):
    tier, experts = placed2
    d = door(tier, experts)
    try:
        assert d.warm_install(routers(), rows_table(), topk=K, max_sel=2, pred_cpus=pred_cpus(), selftest=False)["mode"] == "on"
        x = (torch.randn(2, H) * 0.5).to(torch.bfloat16)
        ids = torch.tensor([[0, 1], [2, -1]], dtype=torch.int32)
        for i in range(20):
            call(d, i % L, x, ids, torch.ones(2, 2))
            if i == 9:
                assert k.lib().formhp_warm_set_predictor(d._h, None, 0) == 0   # no predictor: the workers predict after the run
        s = d.warm_stats()
        assert s["pred_threads"] == 0 and s["pred_jobs"] <= 10
    finally:
        drop(d)   # frees the warm-up (and its predictor pool) while jobs may be in flight


def test_vector_input_quantisation_matches_the_scalar_rule(placed2):
    """The predictor's logits on the AVX2-quantised rows equal a float64 reference on rows quantised by the scalar rule
    (d = amax / 127 per 32 values, q = rint(x / d) half to even): a one-step difference in any value would show."""
    tier, experts = placed2
    d = door(tier, experts)
    try:
        r = routers(9)
        # formhp-e1-cpuwarm-1103: this test pins the int8 table path (the default is now Basalt's 4-bit one, pinned in
        # test_formhp_e1_cpuwarm_1103.py); the INPUT quantisation under test is the same for both
        assert d.warm_install(r, rows_table(), topk=K, max_sel=1, pred_cpus=[], selftest=False, router_bits=8)["mode"] == "on"
        g = torch.Generator().manual_seed(4)
        x = (torch.randn(3, H, generator=g) * 3.0)
        x[0, :32] = 0.0                       # an all-zero block: d = 0, q = 0
        x[1, 5] = 1e4                         # an outlier block
        x[2, 40:72] = 0.5                     # ties at .5 after scaling appear in rint
        xb = x.to(torch.bfloat16)
        out = torch.empty(3, E)
        assert k.lib().formhp_warm_logits(d._h, 1, xb.data_ptr(), 3, out.data_ptr()) == 0
        xf = xb.float().numpy().reshape(3, H // 32, 32)
        amax = np.abs(xf).max(axis=2).astype(np.float32)
        dd = amax / np.float32(127.0)
        inv = np.where(dd > 0, np.float32(1.0) / np.where(dd > 0, dd, 1), 0).astype(np.float32)
        q = np.rint(xf * inv[..., None]).astype(np.float64)
        wq, ws = CW.quantize_router(r[1])
        wq = wq.numpy().astype(np.float64).reshape(E, H // 32, 32)
        ws = ws.numpy().astype(np.float64)
        ref = np.einsum("tbi,ebi->teb", q, wq) * ws[None] * dd.astype(np.float64)[:, None, :]
        np.testing.assert_allclose(out.numpy(), ref.sum(axis=2), rtol=2e-5, atol=1e-4)
    finally:
        drop(d)


# -- the predictor's cpus -------------------------------------------------------------------------------------------
def test_predictor_cpus_are_free_siblings_round_robin_over_the_worker_ccds(monkeypatch):
    ccds = [T.Ccd(0, tuple(range(0, 8)) + tuple(range(16, 24)), tuple(range(0, 8))),
            T.Ccd(1, tuple(range(8, 16)) + tuple(range(24, 32)), tuple(range(8, 16)))]

    class Tier:
        pool_cpus = [(0, tuple(range(0, 8))), (1, tuple(range(8, 16)))]

    Tier.ccds = ccds
    d = R.DoorCpuTier.__new__(R.DoorCpuTier)
    d.tier = Tier()
    monkeypatch.setattr(R.os, "sched_getaffinity", lambda pid: set(range(32)))
    monkeypatch.setattr(T, "reserved_cpus", lambda: (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31))
    got = d.predictor_cpus(4)
    assert got == [22, 23, 29, 30], got   # 16 = the poller's (lowest free of the first worker CCD), 31 reserved elsewhere
    assert d.predictor_cpus(0) == []
    assert len(d.predictor_cpus(64)) == 16 - 2   # every free sibling, no more


def test_env_default_and_interval_line_fields():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CPU_WARM_PRED_THREADS.get() == 4, "new feature default ON"
    d = {kk: 0.0 for kk in CW.STAT_NAMES}
    d.update(windows=10, jobs=480, items=300, hit_full=50, miss=200, max_sel=6, enabled=1, pred_jobs=480, sel_run_end=240,
             pred_threads=4, split=1)
    line = CW.interval_line(None, d)
    assert "pred_threads=4 read_mode=split" in line and "sel_by_run_end=0.50" in line
    assert "recur_rate=" in line and "recent_hit=" in line
    assert len(CW.STAT_NAMES) == k.lib().formhp_warm_nstats()
