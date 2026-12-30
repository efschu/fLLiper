# SPDX-License-Identifier: Apache-2.0
"""formhp-cpuwarm-1026: the CPU tier's next-layer warm-up (Basalt CpuWarm) in the door adapter.

Pinned here:
  * the int8 router (Basalt's router_int8 + an int8 input) ranks like the fp32 router (top-k agreement);
  * after a door request of layer l the pool workers select layer l+1's likeliest CPU-held experts by Basalt's rule (per token
    top k, softmax over the k, summed per expert, GPU-held ones skipped) and read them; the request of layer l+1 counts them
    as hits, the others as misses; windows are counted on the layer wrap;
  * the warm-up never changes a result: door outputs are bit-identical with and without it, also under back-to-back requests
    that halt jobs mid-way (no deadlock, no participant left inside);
  * install: default ON, the boot self-test names itself in ONE FORMHP-CPU-WARM line; a refused input is a named fall-back and
    the door serves as before;
  * the interval line's least-squares saving recovers known coefficients; GRAPHCLOCK's door_stats_reader exposes ``warm``.
CPU only, one file, plain pytest (never -n). Synthetic experts and routers, no checkpoint.
"""

from __future__ import annotations

import ctypes
import logging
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

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, L, E, NCPU, K = 512, 128, 3, 12, 6, 4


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
def placed():
    c = _cpus()
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
        yield t, t.place([expert(10 * i) for i in range(NCPU)])


def routers(seed=7):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(E, H, generator=g).to(torch.bfloat16) for _ in range(L)]


def rows_table():
    rows = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        cpu = [(e + l) % E for e in range(NCPU)]   # a different CPU-held set per layer
        for r, e in enumerate(cpu):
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


def bits(t):
    return t.contiguous().view(torch.int32)


def expected_selection(d, layer, x, rows, max_sel):
    """Basalt's warm_select in Python on the C predictor's logits."""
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


def test_env_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CPU_WARM.get() is True, "new feature default ON"
    assert envs.FLLIPER_FORMHP_CPU_WARM_MAX.get() == 0, "0 = derived from the L3 size"


def test_int8_router_ranks_like_fp32():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(64, H, generator=g)
    q, d = CW.quantize_router(w)
    assert q.dtype == torch.int8 and d.shape == (64, H // 32)
    deq = (q.float().reshape(64, H // 32, 32) * d.unsqueeze(2)).reshape(64, H)
    assert torch.allclose(deq, w, atol=float(d.max()) * 0.51)
    assert CW.auto_max_sel(2_768_896, 32 << 20) == 6 and CW.auto_max_sel(2_768_896, None) == 1
    assert CW.auto_max_sel(1, 1 << 40) == CW.MAX_SEL


def test_select_read_and_hit_accounting(placed, caplog):
    tier, experts = placed
    d = door(tier, experts)
    try:
        rows = rows_table()
        with caplog.at_level(logging.INFO, logger=CW.__name__):
            st = d.warm_install(routers(), rows, topk=K, max_sel=3)
        assert st["mode"] == "on", st
        assert st["agree"] >= 0.8 and st["stop_us"] < 20_000
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CPU-WARM")]
        assert lines and lines[-1] == st["line"] and "max_sel=3 (env)" in st["line"]
        g = torch.Generator().manual_seed(11)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        want = expected_selection(d, 1, x, rows, 3)
        assert want, "the synthetic router must predict some CPU expert"
        # layer 0 request (row 0 of the CPU arena) -> warm-up of layer 1 on the same x
        ids0 = torch.full((3, 2), -1, dtype=torch.int32)
        ids0[0, 0] = 0
        call(d, 0, x, ids0, torch.ones(3, 2))
        time.sleep(0.3)   # the job finishes long before (tiny experts)
        # layer 1: request the first predicted row and one CPU row that was NOT predicted
        other = next(r for r in range(NCPU) if r not in want)
        ids1 = torch.full((3, 2), -1, dtype=torch.int32)
        ids1[0, 0], ids1[1, 1] = want[0], other
        call(d, 1, x, ids1, torch.ones(3, 2))
        s = d.warm_stats()
        assert s["warm_reqs"] == 1 and s["items"] == 2
        assert s["hit_full"] == 1 and s["miss"] == 1 and s["hit_part"] == 0 and s["cut"] == 0
        assert s["sel"] == len(want) and s["wasted"] == len(want) - 1
        assert s["windows"] == 1 and s["jobs"] == 2   # the layer-1 request launched layer 2's job
        assert s["bytes"] >= len(want) * (experts[0].gu.numel() + experts[0].down.numel())
        # the next window: layer 0 again -> windows 2; the job for layer 2 had no request -> orphan
        call(d, 0, x, ids0, torch.ones(3, 2))
        s2 = d.warm_stats()
        assert s2["windows"] == 2 and s2["orphan"] == 1
    finally:
        drop(d)


def test_results_bit_identical_with_warm_and_under_back_to_back_halts(placed):
    tier, experts = placed
    plain, warm = door(tier, experts), door(tier, experts)
    try:
        rows = rows_table()
        assert warm.warm_install(routers(), rows, topk=K, max_sel=CW.MAX_SEL)["mode"] == "on"
        g = torch.Generator().manual_seed(5)
        for i in range(300):
            n = 1 + i % 8
            x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
            ids = torch.full((n, K), -1, dtype=torch.int32)
            for r in range(n):
                for j, e in enumerate(torch.randperm(NCPU, generator=g)[: 1 + r % 3].tolist()):
                    ids[r, j] = e
            w = torch.rand(n, K, generator=g)
            a = call(plain, i % L, x, ids, w)
            b = call(warm, i % L, x, ids, w)   # halts the previous job, launches the next one, no sleep in between
            assert torch.equal(bits(a), bits(b)), f"request {i}"
        s = warm.warm_stats()
        assert s["jobs"] > 0 and s["windows"] == 100
        assert s["rn"] == 300 and s["warm_reqs"] + s["orphan"] + s["skip_busy"] > 0
    finally:
        drop(plain)
        drop(warm)
    assert tier.run([(experts[0], torch.randn(1, H))])[0].shape == (1, H)   # the group still runs (no participant stuck)


def test_refused_input_is_a_named_fallback_and_the_door_serves(placed, caplog):
    tier, experts = placed
    d = door(tier, experts)
    try:
        with caplog.at_level(logging.WARNING, logger=CW.__name__):
            st = d.warm_install(routers()[:2], rows_table(), topk=K)
        assert st["mode"] == "fallback" and "router layers 2 != door layers 3" in st["reason"]
        assert any("FORMHP-CPU-WARM fallback=off" in r.getMessage() for r in caplog.records)
        assert d.warm_stats() is None
        x = torch.randn(2, H).to(torch.bfloat16)
        ids = torch.tensor([[1, -1], [2, 3]], dtype=torch.int32)
        assert torch.isfinite(call(d, 0, x, ids, torch.ones(2, 2))).all()
    finally:
        drop(d)


def test_fit_recovers_known_costs_and_the_line():
    rng = np.random.default_rng(0)
    a, b, c = 10.0, 72.0, 20.0   # us
    d = {k: 0.0 for k in CW.STAT_NAMES}
    for _ in range(400):
        x1, x2 = int(rng.integers(0, 7)), int(rng.integers(0, 3))
        y = (a + b * x1 + c * x2 + rng.normal(0, 1)) * 1e3
        d["rn"] += 1; d["rx1"] += x1; d["rx2"] += x2; d["ry"] += y
        d["rx1x1"] += x1 * x1; d["rx2x2"] += x2 * x2; d["rx1x2"] += x1 * x2; d["rx1y"] += x1 * y; d["rx2y"] += x2 * y
    fit = CW.fit_saving(d)
    assert fit is not None and abs(fit["saved_us_per_item"] - (b - c)) < 1.0
    d.update(windows=10, jobs=470, items=300, hit_full=50, miss=200, max_sel=6, enabled=1)
    line = CW.interval_line(None, d)
    assert line.startswith("FORMHP-CPU-WARM rank=0 windows=10") and "hits=5.0" in line and "misses=20.0" in line
    assert "saved_us_per_window=" in line and "saved_us_per_window=-" not in line
    assert CW.fit_saving({**d, "rx2": 0.0}) is None


def test_graphclock_reader_exposes_warm():
    from flliper.srt.formhp_graphclock import door_stats_reader

    class Tier:
        def warm_stats(self):
            return {"jobs": 1.0}

    class Rt:
        tiers = [Tier()]

    assert door_stats_reader(Rt()).warm() == {"jobs": 1.0}
