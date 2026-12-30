# SPDX-License-Identifier: Apache-2.0
"""formhp-e1-cpuwarm-1103 (Paket E1, E): CpuWarm further toward Basalt.

Pinned here:
  * the 4-bit router codes are Basalt's (``Basalt`` @ b9f9b125 src/core/verify.cpp router_codes 316-366, CpuWarm
    layout 74-79) byte for byte, and the C predictor's 4-bit logits equal an exact integer reference;
  * PRECISION (never requantise, only W4A16/W8A16/W16A16): the 4-bit estimator never reaches a result -- door
    outputs are bit-identical with no warm-up, the 4-bit estimator, the int8 one and an ADVERSARIAL one (negated router), with the
    live predictor threads (4, as in the boot) and without, while the selections provably differ; the weight bytes are unchanged;
  * the install keeps 4 bit only within AGREE_MARGIN of int8's measured agreement (else int8 by name, both values in the line);
  * sel_eff follows the measured gap (p75, jobs whose selection was not ready excluded): long gaps -> the cap, short -> 1;
  * the recent gate: recent picks that are never requested become shadow picks (not read, still accounted), and come back once
    they are requested more often per pick than the router's;
  * defaults ON, the ON line names router_bits / gap_sel / recent_gate, the interval line carries the e1 part, FEATURE-EFFECT
    ``cpu-warm-e1`` writes its line.
CPU only, one file, plain pytest (never -n). Synthetic experts and routers, no checkpoint.
"""

from __future__ import annotations

import ctypes
import hashlib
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

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, L, E, NCPU, K = 512, 128, 3, 12, 6, 4


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed):
    return k.expert_from_native_projections(proj(I, H, seed), proj(I, H, seed + 1), proj(H, I, seed + 2))


@pytest.fixture(scope="module")
def placed():
    c = tuple(sorted(os.sched_getaffinity(0))[:2])
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
        yield t, t.place([expert(10 * i) for i in range(NCPU)])


def routers(seed=7, sign=1.0):
    g = torch.Generator().manual_seed(seed)
    return [(sign * torch.randn(E, H, generator=g)).to(torch.bfloat16) for _ in range(L)]


def rows_table():
    rows = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for r, e in enumerate([(e + l) % E for e in range(NCPU)]):
            rows[l, e] = r
    return rows


def door(tier, experts):
    d = R.DoorCpuTier.__new__(R.DoorCpuTier)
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


def job_rows(d, slot):
    buf = (ctypes.c_int64 * (5 + CW.MAX_SEL))()
    n = k.lib().formhp_warm_test_job(d._h, slot, buf, len(buf))
    return [int(v) for v in list(buf)[5:n]] if n >= 5 else []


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


# ---------------------------------------------------------------------------------------------------------------------
def basalt_router_codes4(w: torch.Tensor):
    """Basalt router_codes' q4 branch, transcribed scalar by scalar (verify.cpp 349-359)."""
    v = w.to(torch.float32).numpy()
    E_, H_ = v.shape
    NB = H_ // 32
    q = np.zeros((E_, NB * 16), dtype=np.uint8)
    s = np.zeros((E_, NB), dtype=np.float32)
    for r in range(E_):
        for b in range(NB):
            blk = v[r, b * 32:(b + 1) * 32]
            amax = np.float32(np.abs(blk).max())
            d = np.float32(amax / np.float32(7.0))
            s[r, b] = d
            for i in range(16):
                c0 = int(np.rint(blk[i] / d)) if d > 0 else 0
                c1 = int(np.rint(blk[i + 16] / d)) if d > 0 else 0
                q[r, b * 16 + i] = (min(7, max(-7, c0)) + 8) | ((min(7, max(-7, c1)) + 8) << 4)
    return q, s


def test_env_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CPU_WARM_ROUTER_BITS.get() == 4, "Basalt's 4-bit router by default (while not measured worse)"
    assert envs.FLLIPER_FORMHP_CPU_WARM_ROUTER_FORCE.get() is False
    assert envs.FLLIPER_FORMHP_CPU_WARM_GAP_SEL.get() is True and envs.FLLIPER_FORMHP_CPU_WARM_RECENT_GATE.get() is True
    assert envs.FLLIPER_FORMHP_CPU_WARM_ADAPT_JOBS.get() == 512 and envs.FLLIPER_FORMHP_CPU_WARM_ADAPT_MIN.get() == 64


def test_router4_is_basalts_layout():
    g = torch.Generator().manual_seed(4)
    w = (torch.randn(5, 96, generator=g) * 0.03).to(torch.bfloat16)
    w[0, :32] = 0   # an all-zero block: d = 0, codes 8
    q, d = CW.quantize_router4(w)
    qb, sb = basalt_router_codes4(w)
    assert q.dtype == torch.uint8 and q.shape == (5, 48) and d.shape == (5, 3)
    assert np.array_equal(q.numpy(), qb), "byte layout / rounding differs from Basalt router_codes"
    assert np.array_equal(d.numpy(), sb)
    deq = CW.dequant_router4(q, d)
    assert torch.allclose(deq, w.float(), atol=float(d.max()) * 0.51)
    assert (q[0, :16] == 0x88).all()


def test_c_logits_4bit_equal_integer_reference(placed):
    tier, experts = placed
    d = door(tier, experts)
    try:
        r = routers()
        _install(d, max_sel=3, period=512, min_n=64)
        assert d.warm.router_bits == 4
        g = torch.Generator().manual_seed(9)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        lg = torch.empty(3, E)
        assert k.lib().formhp_warm_logits(d._h, 1, x.data_ptr(), 3, lg.data_ptr()) == 0
        # reference: x -> int8 per 32 (amax / 127, round half even), w -> Basalt 4-bit codes; exact integer dots per block
        xf = x.float().numpy().reshape(3, H // 32, 32)
        xd = (np.abs(xf).max(axis=2).astype(np.float32) / np.float32(127.0)).astype(np.float32)
        inv = np.where(xd > 0, np.float32(1.0) / np.where(xd > 0, xd, 1), 0).astype(np.float32)   # the C rule: x * (1/d)
        xq = np.rint(xf * inv[..., None]).astype(np.int64)
        q, s = basalt_router_codes4(r[1])
        lo = (q.reshape(E, H // 32, 16) & 0x0F).astype(np.int64) - 8
        hi = (q.reshape(E, H // 32, 16) >> 4).astype(np.int64) - 8
        wq = np.concatenate([lo, hi], axis=2)
        ref = np.einsum("tbi,ebi->teb", xq, wq).astype(np.float64) * (xd[:, None, :] * s[None, :, :]).astype(np.float64)
        np.testing.assert_allclose(lg.numpy(), ref.sum(axis=2), rtol=2e-5, atol=1e-4)
    finally:
        drop(d)


def test_install_keeps_4bit_only_within_the_margin_of_int8(placed):
    """Review E1 (2): both widths measured on the real routers; random routers rank worse in 4 bit -> int8 BY NAME; routers that
    4 bit represents exactly -> 4 bit; ROUTER_FORCE keeps 4 bit regardless."""
    tier, experts = placed
    d = door(tier, experts)
    try:
        rr = [torch.randn(E, H, generator=torch.Generator().manual_seed(40 + l)).to(torch.bfloat16) for l in range(L)]
        d.warm = CW.CpuWarm(k.lib(), d._h, L, n_pools=1, n_ccd_l3=1)
        st = d.warm.install(rr, rows_table(), topk=K, expert_bytes=1, max_sel=3, pred_cpus=[], selftest=False, router_bits=4)
        assert st["mode"] == "on" and st["agree4"] >= 0 and st["agree8"] >= 0
        if st["agree4"] < st["agree8"] - CW.AGREE_MARGIN:
            assert d.warm.router_bits == 8 and "agree4=" in st["line"] and "int8 copy" in st["line"]
        else:
            assert d.warm.router_bits == 4 and "within margin" in st["line"]
        drop(d)
        d = door(tier, experts)
        # 4-bit-exact routers: every 32-block holds integers -7..7 with amax 7 -> 4 bit loses nothing
        g = torch.Generator().manual_seed(41)
        ex = []
        for _ in range(L):
            c = torch.randint(-7, 8, (E, H // 32, 32), generator=g).float()
            c[:, :, 0] = 7.0
            ex.append((c * 0.01).reshape(E, H).to(torch.bfloat16))
        d.warm = CW.CpuWarm(k.lib(), d._h, L, n_pools=1, n_ccd_l3=1)
        st = d.warm.install(ex, rows_table(), topk=K, expert_bytes=1, max_sel=3, pred_cpus=[], selftest=False, router_bits=4)
        assert d.warm.router_bits == 4 and st["agree4"] >= st["agree8"] - CW.AGREE_MARGIN, st["line"]
        assert "router_bits=4 (Basalt verify.cpp:74-79; agree4=" in st["line"] and "agree8=" in st["line"]
        drop(d)
        d = door(tier, experts)
        d.warm = CW.CpuWarm(k.lib(), d._h, L, n_pools=1, n_ccd_l3=1)
        st = d.warm.install(rr, rows_table(), topk=K, expert_bytes=1, max_sel=3, pred_cpus=[], selftest=False, router_bits=4,
                            router_force=True)
        assert d.warm.router_bits == 4
        st = d.warm.install(rr, rows_table(), topk=K, expert_bytes=1, max_sel=3, pred_cpus=[], selftest=False, router_bits=8)
        assert d.warm.router_bits == 8 and st["agree4"] == -1.0
    finally:
        drop(d)


def live_pred_cpus():
    """The boot runs 4 predictor threads (FLLIPER_FORMHP_CPU_WARM_PRED_THREADS): as many as this host has beyond the workers."""
    allowed = sorted(os.sched_getaffinity(0))
    return allowed[2:6]


def _weights_digest(experts):
    h = hashlib.sha256()
    for e in experts:
        for t in (e.gu, e.down):
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def test_precision_estimator_never_reaches_a_result(placed):
    """The 4-bit estimator only chooses which bytes are LOADED; the door computes the real top k with the checkpoint's
    weights. Outputs are bit-identical for: no warm-up, 4-bit, int8, an adversarial (negated) router -- with reads completed (sleep)
    and with jobs halted mid-way (back-to-back); and the selections of 4-bit and adversarial differ (the estimator was live)."""
    tier, experts = placed
    digest0 = _weights_digest(experts)
    plain = door(tier, experts)
    w4, w8, adv = door(tier, experts), door(tier, experts), door(tier, experts)
    try:
        rows = rows_table()
        pc = live_pred_cpus()
        for dd, rr, b, p in ((w4, routers(), 4, pc), (w8, routers(), 8, []), (adv, routers(sign=-1.0), 4, pc)):
            dd.warm = CW.CpuWarm(k.lib(), dd._h, L, n_pools=1, n_ccd_l3=1)
            st = dd.warm.install(rr, rows, topk=K, expert_bytes=1, max_sel=CW.MAX_SEL, pred_cpus=p, selftest=False, router_bits=b,
                                 router_force=True)
            assert st["mode"] == "on" and dd.warm.router_bits == b, st
            assert dd.warm.pred_cpus == list(p)
        g = torch.Generator().manual_seed(5)
        differ = 0
        for i in range(240):
            n = 1 + i % 6
            x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
            ids = torch.full((n, K), -1, dtype=torch.int32)
            for r in range(n):
                for j, e in enumerate(torch.randperm(NCPU, generator=g)[: 1 + r % 3].tolist()):
                    ids[r, j] = e
            wt = torch.rand(n, K, generator=g)
            outs = [call(dd, i % L, x, ids, wt) for dd in (plain, w4, w8, adv)]
            for o in outs[1:]:
                assert torch.equal(bits(outs[0]), bits(o)), f"request {i}: the estimator reached a result"
            if i % 3 == 0 and i % 2 == 0:
                time.sleep(0.003)   # half the requests let the reads complete, the rest halt them mid-way
                s4 = sorted(job_rows(w4, k.lib().formhp_warm_test_hold_slot(w4._h, 0, 0)))
                sa = sorted(job_rows(adv, k.lib().formhp_warm_test_hold_slot(adv._h, 0, 0)))
                differ += int(s4 != sa)
        assert differ > 0, "4-bit and adversarial estimators selected the same experts every time: the estimator was not live"
        for dd in (w4, w8, adv):
            s = dd.warm_stats()
            assert s["jobs"] > 0 and s["router_bits"] in (4, 8) and s["sel"] > 0
        if pc:
            assert w4.warm_stats()["pred_jobs"] > 0 and w4.warm_stats()["pred_threads"] == len(pc), "the predictor threads ran"
        assert _weights_digest(experts) == digest0, "a warm-up wrote expert bytes"
    finally:
        for dd in (plain, w4, w8, adv):
            drop(dd)


def _install(d, *, max_sel, period, min_n, gap=1, gate=1):
    d.warm = CW.CpuWarm(k.lib(), d._h, L, n_pools=1, n_ccd_l3=1)
    st = d.warm.install(routers(), rows_table(), topk=K, expert_bytes=1, max_sel=max_sel, pred_cpus=[], selftest=False, router_bits=4,
                        router_force=True)
    assert st["mode"] == "on", st
    assert k.lib().formhp_warm_set_adapt(d._h, gap, gate, period, min_n) == 0
    return st


def test_sel_eff_follows_the_measured_gap(placed):
    tier, experts = placed
    d = door(tier, experts)
    try:
        _install(d, max_sel=4, period=16, min_n=10_000)
        g = torch.Generator().manual_seed(21)
        x = (torch.randn(2, H, generator=g) * 0.5).to(torch.bfloat16)
        ids = torch.full((2, 2), -1, dtype=torch.int32)
        ids[0, 0], ids[1, 0] = 0, 1
        # live path, long gaps: every read completes, gap >> read time per expert -> sel_eff = the cap
        for i in range(60):
            call(d, i % L, x, ids, torch.ones(2, 2))
            time.sleep(0.02)
        s = d.warm_stats()
        assert s["adapt"] >= 1 and s["texp_us"] > 0 and s["gap_us"] > 1000, s
        assert s["sel_eff"] == 4
        # live path, back to back: jobs are booked (ready ones into the p75, the others into gap_zero) and sel_eff is always the
        # last decision's round(gap_p75 / texp) within [1, cap]
        for i in range(300):
            call(d, i % L, x, ids, torch.ones(2, 2))
        s2 = d.warm_stats()
        assert s2["gap_n"] > s["gap_n"], s2
        assert s2["sel_eff"] == max(1, min(4, int(np.floor(s2["gap_us"] / s2["texp_us"] + 0.5)))), s2
        # the rule on the booking at the door's request entry (test hook = what warm_snapshot books): gap 10 us, 100 us/expert -> 1
        assert k.lib().formhp_warm_set_adapt(d._h, 1, 1, 16, 10_000) == 0
        for _ in range(16):
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 10.0, 100_000.0, 1, 1)
        assert r == 1 and d.warm_stats()["texp_us"] == pytest.approx(100.0)
        for _ in range(16):   # 260 / 100 -> 3 (rounded); the read time of the last period carries over
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 260.0, 0.0, 0, 1)
        assert r == 3
        # p75, not the median: 12 short gaps + 4 long -> the median would say 1, p75 says 3
        for i in range(16):
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 100.0 if i < 12 else 300.0, 0.0, 0, 1)
        assert r == 3 and d.warm_stats()["gap_us"] == pytest.approx(300.0)
        # review E1 (3): jobs whose selection was not ready never enter the quantile -- 3 of 4 jobs not ready, sel_eff stays 3
        g0 = d.warm_stats()["gap_zero"]
        for i in range(64):
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 260.0 if i % 4 == 0 else 0.0, 0.0, 0, 1 if i % 4 == 0 else 0)
        s3 = d.warm_stats()
        assert s3["gap_zero"] - g0 == 48 and r == 3 and s3["sel_eff"] == 3, s3
        for _ in range(16):   # never above the L3 cap
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 1e6, 0.0, 0, 1)
        assert r == 4 and d.warm_stats()["adapt_ns"] > 0
        # gap_sel off: the cap, whatever the gap
        assert k.lib().formhp_warm_set_adapt(d._h, 0, 1, 16, 10_000) == 0
        for _ in range(16):
            r = k.lib().formhp_warm_test_adapt_sample(d._h, 10.0, 100_000.0, 1, 1)
        assert r == 4 and d.warm_stats()["gap_sel_on"] == 0
    finally:
        drop(d)


def test_recent_gate_shadows_unrequested_and_restores_requested(placed):
    tier, experts = placed
    d = door(tier, experts)
    try:
        rows = rows_table()
        _install(d, max_sel=CW.MAX_SEL, period=16, min_n=4, gap=0)
        g = torch.Generator().manual_seed(31)
        xs = [(torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
        want = {(l, c): expected_selection(d, l, xs[c], rows, CW.MAX_SEL) for l in range(L) for c in range(4)}
        # phase 1: every request asks ONLY its router's top pick; the previous request of the layer had another x's pick
        # -> recent picks are never requested, router picks are: the gate shadows the recent picks
        for i in range(120):
            l, c = i % L, (i // L) % 4
            ids = torch.full((1, 2), -1, dtype=torch.int32)
            ids[0, 0] = want[(l, c)][0] if want[(l, c)] else 0
            call(d, l, xs[c], ids, torch.ones(1, 2))
            time.sleep(0.004)
        s = d.warm_stats()
        assert s["recent_decide_off"] >= 1 and s["recent_on"] == 0, s
        assert s["prec_recent"] < s["prec_router"]
        sh0 = s["recent_shadow"]
        rs0 = s["recent_sel"]
        for i in range(30):
            l, c = i % L, (i // L) % 4
            ids = torch.full((1, 2), -1, dtype=torch.int32)
            ids[0, 0] = want[(l, c)][0] if want[(l, c)] else 0
            call(d, l, xs[c], ids, torch.ones(1, 2))
            time.sleep(0.004)
        s1 = d.warm_stats()
        assert s1["recent_shadow"] > sh0, "off: the recent picks go on as shadow picks"
        assert s1["recent_sel"] == rs0, "off: no recent pick is read"
        # phase 2: one fixed x; each layer requests a fixed CPU row the router does NOT pick -> it is the layer's previous
        # request (a recent pick) every time and requested every time; the router picks never are -> the gate reads them again
        x = xs[0]
        fixed = {}
        for l in range(L):
            cand = [r for r in range(NCPU) if r not in expected_selection(d, l, x, rows, CW.MAX_SEL)]
            fixed[l] = cand[0] if cand else 0
        for i in range(150):
            l = i % L
            ids = torch.full((1, 2), -1, dtype=torch.int32)
            ids[0, 0] = fixed[l]
            call(d, l, x, ids, torch.ones(1, 2))
            time.sleep(0.004)
        s2 = d.warm_stats()
        assert s2["recent_decide_on"] >= 1 and s2["recent_on"] == 1, s2
        assert s2["recent_sel"] > rs0, "on again: recent picks are read"
    finally:
        drop(d)


def test_on_line_interval_line_and_feature_effect(placed, caplog):
    tier, experts = placed
    d = door(tier, experts)
    try:
        with caplog.at_level(logging.INFO, logger=CW.__name__):
            st = d.warm_install(routers(), rows_table(), topk=K, max_sel=3, pred_cpus=[])
        assert st["mode"] == "on", st
        line = st["line"]
        assert "router_bits=" in line and "gap_sel=on" in line and "recent_gate=on" in line and "adapt_period=512" in line
        assert ("router_bits=4 (Basalt verify.cpp:74-79; agree4=" in line) or ("router_bits=8 (agree4=" in line)
        assert "agree8=" in line
        prev = d.warm_stats()
        g = torch.Generator().manual_seed(3)
        x = (torch.randn(2, H, generator=g) * 0.5).to(torch.bfloat16)
        ids = torch.tensor([[0, 1], [2, -1]], dtype=torch.int32)
        for i in range(30):
            call(d, i % L, x, ids, torch.ones(2, 2))
            time.sleep(0.002)
        now = d.warm_stats()
        from flliper.srt import feature_effect as fe

        il = CW.interval_line(prev, now, rank=0, peer_door_ms=[3.0, 4.0, 5.0], door_ms=[1.0, 1.5])
        assert "e1: router_bits=" in il and "sel_eff=3/3" in il and "recent_read=on" in il
        f = fe._FEATURES[CW.FE_NAME]
        fl = fe.line_for(f, 60.0)
        assert fl.startswith("FEATURE-EFFECT name=cpu-warm-e1") and "metric=peer_door_ms_per_replay" in fl and "target=2.50" in fl
        assert "verdict=" in fl and "sel_eff=3" in fl and "door_ms=1.25" in fl and "adapt_us=" in fl
        assert "door_request_entry(critical_path)" in fl
        f.clear()
    finally:
        drop(d)
