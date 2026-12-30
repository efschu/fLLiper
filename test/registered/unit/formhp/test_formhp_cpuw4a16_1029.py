# SPDX-License-Identifier: Apache-2.0
"""formhp-cpuw4a16-1029 (experts compute W4A16 everywhere, no int8 activations): the CPU tier's W4A16
kernel and its mirror in the zero-copy assist.

  * the kernel against the float64 oracle on the ggml blocks: fp32-accumulation error only, orders below Q8_0;
  * ONE result per (row, token): token grouping 1..9, prefetch, r1_min_nt, row slices, the pool (steal / fuse, 1 and 2 pools,
    threads) -- all bit-equal to the single-thread kernel;
  * the door adapter body (bf16 x widened into the record, no quantiser) = single-thread kernel + ascending-k combine;
  * the assist's host build (formhp_zc_math.cuh, a16 = 1) bit-equal to the AVX2 kernel, expert and split combine;
  * the decision: W4A16 by default; FLLIPER_FORMHP_CPU_W4A16=0 -> Q8_0, the assist follows, PFHYB / the prefill CPU split off;
  * the numerics harness: the W4A16 CPU tier sits much nearer marlin_w4a16 than the Q8_0 one.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I = 2560, 640


def blocks_expert(seed, n_embd=H, n_ff=I, sg=0.013, su=0.021, sd=0.034):
    """Random ggml blocks with every UE4M3 scale code family: normal, subnormal (e = 0), 0, the NaN code 0x7F, the sign bit."""
    g = torch.Generator().manual_seed(seed)
    gu = torch.randint(0, 256, (2 * n_ff, n_embd // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (n_embd, n_ff // 64, 36), dtype=torch.uint8, generator=g)
    for t in (gu, dn):
        t[..., :4] = torch.randint(30, 80, t[..., :4].shape, dtype=torch.uint8, generator=g)
    gu[0, 0, :4] = torch.tensor([0, 0x7F, 0x80 | 50, 5], dtype=torch.uint8)
    dn[3, 1, :4] = torch.tensor([7, 0, 0xFF, 60], dtype=torch.uint8)
    return k.ExpertGGML(gu.contiguous(), dn.contiguous(), sg, su, sd)


def xbf(t, n=H, seed=0, scale=0.7):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(t, n, generator=g) * scale
    x[:, 11] *= 30.0  # an outlier channel
    return x.to(torch.bfloat16).float()


def bits(t):
    return t.contiguous().view(torch.int32)


@pytest.fixture(autouse=True)
def _fresh_decision(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_W4A16", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_KERNEL", raising=False)
    k._reset_tier_kernel_for_tests()
    yield
    k._reset_tier_kernel_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------------------------------------------------
def test_w4a16_is_fp32_close_to_the_float64_oracle_and_q8_is_not():
    e = blocks_expert(3)
    x = xbf(5, seed=1)
    ref = k.expert_forward_ggml_float64(e, x)
    w = k.expert_forward_single(e, x, k.KERNEL_W4A16).double().numpy()
    q = k.expert_forward_single(e, x, k.KERNEL_Q8_BASALT).double().numpy()
    rw, rq = k._rel_l2(w, ref), k._rel_l2(q, ref)
    assert rw < 1e-6, rw
    assert rq > 100 * rw, (rq, rw)  # the old arithmetic is orders of magnitude off the exact result


def test_oracle_dequant_is_the_ggml_reference_decoder():
    """ggml_dequant_float64 (the self-test's oracle) against gguf's own NVFP4 decoder (no global scale, codes at their value)."""
    gq = pytest.importorskip("gguf.quants")
    e = blocks_expert(5, n_embd=256, n_ff=128)
    b = e.gu.numpy().reshape(-1, 36).copy()
    b[:, :4] &= 0x7F
    b[:, :4] = np.where(b[:, :4] == 0x7F, 0, b[:, :4])  # the kernel reads the NaN code as 0
    want = gq.NVFP4.dequantize_blocks(b).astype(np.float64).reshape(e.gu.shape[0], -1)
    got = k.ggml_dequant_float64(torch.from_numpy(b.reshape(e.gu.shape)))
    assert np.array_equal(got, want)


@pytest.mark.parametrize("pf,r1", [(0, 3), (1024, 3), (0, 1), (512, 9)])
def test_one_result_per_row_and_token_over_every_grouping(pf, r1):
    e = blocks_expert(7)
    x = xbf(9, seed=2)
    ref = k.expert_forward_single(e, x, k.KERNEL_W4A16, pf=0, r1_min_nt=3)
    got = k.expert_forward_single(e, x, k.KERNEL_W4A16, pf=pf, r1_min_nt=r1)
    assert torch.equal(bits(got), bits(ref))
    for t in range(9):  # T=9 = groups 4+4+1; each token alone gives the same bits
        assert torch.equal(bits(k.expert_forward_single(e, x[t:t + 1], k.KERNEL_W4A16)), bits(ref[t:t + 1]))
    for a, b in ((0, 2), (2, 5), (5, 8)):  # other group splits (2, 3 tokens)
        assert torch.equal(bits(k.expert_forward_single(e, x[a:b], k.KERNEL_W4A16)), bits(ref[a:b]))


def test_row_slices_cut_anywhere_give_the_same_rows():
    """A pool thread gets a slice [r0, r1) of rows -- any cut (odd starts, tails of 1..3 rows) computes each row alike."""
    L = k.lib()
    e = blocks_expert(9)
    x = xbf(2, seed=3)
    gu_row = (H // 64) * 36
    full = torch.empty(2, I)
    L.formhp_gu_rows_f32(e.gu.data_ptr(), gu_row, I * gu_row, H, e.sg, e.su, x.data_ptr(), H, 2, full.data_ptr(), I, 0, I, 0, 3)
    part = torch.full((2, I), float("nan"))
    for r0, r1 in ((0, 3), (3, 4), (4, 11), (11, 333), (333, I)):
        L.formhp_gu_rows_f32(e.gu.data_ptr(), gu_row, I * gu_row, H, e.sg, e.su, x.data_ptr(), H, 2, part.data_ptr(), I, r0, r1,
                             1024, 3)
    assert torch.equal(bits(part), bits(full))
    dn_row = (I // 64) * 36
    out = torch.empty(2, H)
    L.formhp_down_rows_f32(e.down.data_ptr(), dn_row, I, e.sd, full.data_ptr(), I, 2, out.data_ptr(), H, 0, H, 0, 3)
    part = torch.full((2, H), float("nan"))
    for r0, r1 in ((0, 1), (1, 6), (6, 7), (7, 1001), (1001, H)):
        L.formhp_down_rows_f32(e.down.data_ptr(), dn_row, I, e.sd, full.data_ptr(), I, 2, part.data_ptr(), H, r0, r1, 0, 3)
    assert torch.equal(bits(part), bits(out))


def _phys():
    allowed = set(os.sched_getaffinity(0))
    out = []
    for c in T.detect_ccds():
        out.extend(x for x in c.physical if x in allowed)
    return out or sorted(allowed)


def _tier(pools=1, threads=4, **knobs):
    phys = _phys()[: max(2, threads)]
    if pools == 1:
        ccds = [T.Ccd(0, tuple(phys), tuple(phys))]
    else:
        h = len(phys) // 2
        ccds = [T.Ccd(0, tuple(phys[:h]), tuple(phys[:h])), T.Ccd(1, tuple(phys[h:]), tuple(phys[h:]))]
    return T.CpuTier(ccds=ccds, knobs=dict(hugepages=0, **knobs))


@pytest.mark.parametrize("knobs", [dict(), dict(steal=0), dict(steal=0, fuse=0), dict(steal=1, steal_chunk_bytes=4096)],
                         ids=["default", "fused", "two-launch", "small-chunks"])
def test_pool_runs_are_the_single_thread_kernel(knobs):
    ex = [blocks_expert(20 + i) for i in range(3)]
    xs = [xbf(t, seed=30 + t) for t in (1, 4, 7)]
    want = [k.expert_forward_single(e, x, k.KERNEL_W4A16) for e, x in zip(ex, xs)]
    for pools in (1, 2):
        with _tier(pools=pools, **knobs) as t:
            assert t.knobs["kernel"] == k.KERNEL_W4A16
            got = t.run(list(zip(t.place(ex), xs)))
        for g_, w_ in zip(got, want):
            assert torch.equal(bits(g_), bits(w_)), (pools, knobs)


def test_arith_selftest_passes_in_the_pool_path():
    with _tier() as t:
        ok, why = T.arith_selftest(t)
    assert ok, why
    assert "w4a16" in why and "bit-equal" in why


def _door_run(ex, x, ids, w):
    """formhp_tier_run_refs (the poller's adapter body) on a fresh pool: bf16 x [R, H], ids / w [R, K] -> fp32 [R, H]."""
    from flliper.srt.layers.moe.formhp_door_runtime import Geom, TierCall

    R, K = ids.shape
    E = len(ex)
    with _tier() as t:
        placed = t.place(ex)
        refs = (k.ExpertRef * E)()
        for i, p in enumerate(placed):
            refs[i].gu, refs[i].down = p.gu.data_ptr(), p.down.data_ptr()
            refs[i].sg, refs[i].su, refs[i].sd = p.sg, p.su, p.sd
            refs[i].n_embd, refs[i].n_ff = p.n_embd, p.n_ff
        out = torch.empty(R, H, dtype=torch.float32)
        c = TierCall()
        c.seq, c.layer, c.n_rows = 1, 0, R
        c.x, c.ids, c.w, c.out = x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr()
        c.geom = Geom(max_rows=R, hidden=H, topk=K, nslot=2)
        fn = k.lib().formhp_tier_run_refs
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        assert fn(t.group_handle, ctypes.addressof(refs), E, ctypes.addressof(c), None) == 0
    return out


def _window(R=6, K=4, E=3, seed=9):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(R, H, generator=g) * 0.6).to(torch.bfloat16)
    ids = torch.tensor([[0, -1, 1, 2], [2, 0, -1, -1], [-1, -1, -1, -1], [1, 1, 0, 2], [0, 2, -1, 1], [-1, 2, -1, -1]],
                       dtype=torch.int32)[:R, :K] % E
    ids[2] = -1
    ids[0, 1] = ids[1, 2] = ids[1, 3] = ids[4, 2] = ids[5, 0] = ids[5, 2] = ids[5, 3] = -1
    w = (torch.arange(R * K, dtype=torch.float32).reshape(R, K) * 0.07 + 0.1)
    return x, ids, w


def test_door_adapter_body_is_the_w4a16_kernel_plus_the_combine():
    """formhp_tier_run_refs: bf16 x widened straight into the record (no quantiser), W4A16, per row sum_j w_j * expert_j(x) in
    ascending j; a row without a CPU expert is 0."""
    ex = [blocks_expert(40 + i) for i in range(3)]
    x, ids, w = _window()
    out = _door_run(ex, x, ids, w)
    ys = [k.expert_forward_single(e, x.float(), k.KERNEL_W4A16).double() for e in ex]
    for r in range(ids.shape[0]):
        want = torch.zeros(H, dtype=torch.float64)
        for j in range(ids.shape[1]):
            if ids[r, j] >= 0:
                want = (want + w[r, j].double() * ys[int(ids[r, j])][r]).float().double()   # one rounding per slot (fma)
        assert torch.allclose(out[r].double(), want, rtol=1e-6, atol=1e-7), r
    assert torch.equal(out[2], torch.zeros(H))


def test_assist_host_build_is_the_door_bit_for_bit():
    """THE production claim: a CPU row computed by a GPU through the zero-copy assist (formhp_zc_math.cuh, host build, a16 = 1)
    gives exactly the door's bits -- three experts, rows with 0..4 slots, the ascending-k combine."""
    from flliper.srt.layers.moe import formhp_zc as Z

    ex = [blocks_expert(60 + i) for i in range(3)]
    x, ids, w = _window(seed=4)
    door = _door_run(ex, x, ids, w)
    sim, rc = Z._sim_total(Z.sim_lib(), x, ids.numpy(), w, ex, 3, H, I, True)
    assert rc == 0
    assert torch.equal(bits(sim), bits(door)), float((sim - door).abs().max())
    # and the Q8_0 arithmetic (A/B) is NOT what the door computes now
    q8, _ = Z._sim_total(Z.sim_lib(), x, ids.numpy(), w, ex, 3, H, I, False)
    assert not torch.equal(bits(q8), bits(door))


@pytest.mark.parametrize("n,which", [(H, "gu"), (I, "down")])
def test_assist_dot_unit_equals_the_kernel_row(n, which):
    """formhp_zc_sim_row_dot_a16 = the AVX2 W4A16 row dot, row by row: formhp_down_rows_f32 with sd = 1 returns the raw dot
    (x 1 is exact) of any NVFP4 row matrix -- the gate/up rows (n = 2560) and the down rows (n = 640)."""
    from flliper.srt.layers.moe import formhp_zc as Z

    S = Z.sim_lib()
    e = blocks_expert(77)
    mat = e.gu if which == "gu" else e.down
    rows = int(mat.shape[0])
    x = xbf(1, n=n, seed=8)
    raw = torch.empty(1, rows)
    k.lib().formhp_down_rows_f32(mat.data_ptr(), (n // 64) * 36, n, 1.0, x.data_ptr(), n, 1, raw.data_ptr(), rows, 0, rows, 0, 3)
    for r in (0, 1, 17, rows // 2 + 3, rows - 1):
        d = S.formhp_zc_sim_row_dot_a16(mat[r].contiguous().data_ptr(), n // 64, x[0].data_ptr())
        assert np.float32(d) == np.float32(raw[0, r].item()), r


def test_assist_args_carry_the_arithmetic():
    from flliper.srt.layers.moe import formhp_zc as Z

    assert Z.ZcArgs.a16.offset == Z.ZcArgs.n_ent.offset + 4  # pad0 became a16: the size is unchanged
    assert Z.ZcSlotArgs.a16.offset == Z.ZcSlotArgs.z_max.offset + 4 and Z.ZcSlotArgs.tab_gu.offset % 8 == 0
    assert Z.zc_a16() is True


# ---------------------------------------------------------------------------------------------------------------------
# the decision (default W4A16, Notaus -> Q8_0 and the prefill CPU share off)
# ---------------------------------------------------------------------------------------------------------------------
def test_default_is_w4a16_and_the_prefill_cpu_share_is_on(monkeypatch):
    from flliper.srt.layers.moe import formhp_pfhyb as HY
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as PS

    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PREFILL_CPU_SPLIT", raising=False)
    assert k.tier_kernel() == k.KERNEL_W4A16 and k.tier_is_w4a16()
    assert "selftest=PASSED" in k.tier_kernel_why()
    assert T.CpuTier.default_knobs()["kernel"] == k.KERNEL_W4A16
    assert HY.enabled() and PS.split_enabled()


def test_notaus_returns_to_q8_everywhere(monkeypatch):
    from flliper.srt.layers.moe import formhp_pfhyb as HY
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as PS
    from flliper.srt.layers.moe import formhp_zc as Z

    monkeypatch.setenv("FLLIPER_FORMHP_CPU_W4A16", "0")
    assert k.tier_kernel() == k.KERNEL_Q8_FAST and not k.tier_is_w4a16()
    assert "FLLIPER_FORMHP_CPU_W4A16=0" in k.tier_kernel_why()
    assert T.CpuTier.default_knobs()["kernel"] == k.KERNEL_Q8_FAST
    assert not Z.zc_a16()
    assert not HY.enabled() and not PS.split_enabled()  # a Q8_0 CPU tier never takes prefill work
    k._reset_tier_kernel_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_KERNEL", "0")
    assert k.tier_kernel() == k.KERNEL_Q8_BASALT


def test_a_failed_selftest_stops_named_never_q8(monkeypatch):
    """formhp-zca16-1029 (Q1 MUSS 4): no int8 fall-back -- the process stops by name (was: Q8_FAST)."""
    monkeypatch.setattr(k, "w4a16_selftest", lambda: (False, "forced"))
    with pytest.raises(k.FormhpW4A16Failed, match="forced"):
        k.tier_kernel()
    assert k._TIER_WHY == "selftest=FAILED(forced)" and k._TIER_KERNEL is None


# ---------------------------------------------------------------------------------------------------------------------
# numerics harness: the W4A16 tier is the Marlin W4A16 neighbour, the Q8_0 tier is not
# ---------------------------------------------------------------------------------------------------------------------
def test_numerics_w4a16_tier_is_much_nearer_marlin_than_q8():
    pytest.importorskip("gguf.quants")
    from flliper.srt import formhp_tier_numerics as tn

    e = tn.make_synthetic_expert(512, 256, seed=4)
    x = tn.activations(512, 6, seed=1, outliers=True)
    m = tn.expert_marlin_w4a16(x, e)
    dq = tn.compare_formhp_tensors(m, tn.expert_ggml_q8(x, e)).rel_l2
    dw = tn.compare_formhp_tensors(m, tn.expert_ggml_w4a16(x, e)).rel_l2
    tr = tn.expert_truth_fp64(x, e)
    assert dw < 0.5 * dq, (dw, dq)
    assert tn.compare_formhp_tensors(tr, tn.expert_ggml_w4a16(x, e)).rel_l2 < 1e-5
    r = tn.expert_tier_ab(x, e)
    assert r.ok, r.reasons
    assert r.pair("marlin_w4a16", "ggml_w4a16").kind == "decode"
