# SPDX-License-Identifier: Apache-2.0
"""formhp-minachist-1029: the CPU tier and the zero-copy assist compute INT4 g128 (compressed-tensors, Minachist export) experts
W4A16 -- kernel 3 (``KERNEL_W4A16_I4``) on ggml-i4 blocks (int4_expert_layouts: 36-byte block, fp32 group scale in bytes 0..3,
value = (nibble - 8) * scale, sg = su = sd = 1). Shipped weight precision or higher, activations >= 16 bit --
there is no Q8_0 path for this format, a disabled / failed W4A16 path refuses by name.

  * the i4 kernel against the float64 oracle (dequant_ggml_i4_float64): fp32 accumulation only; every weight decodes EXACTLY;
  * one result per (row, token): token groupings, prefetch, r1_min_nt, row slices, the pool (steal / fuse, 1 and 2 pools);
  * the door adapter body under kernel 3 and the assist's host build (formhp_zc_math.cuh, a16 = mode 1 | ZC_WFMT_I4 << 8) bit-equal;
  * the decision: format int4g128 -> kernel 3 after its self-test; FLLIPER_FORMHP_CPU_W4A16=0 / a failed self-test raise
    FormhpCpuInt4Unavailable (never Q8_0); the cache follows the format; knobs refuse a kernel of the wrong block layout;
  * a real expert of the Minachist checkpoint (skipped when the directory is missing).
"""

from __future__ import annotations

import ctypes
import json
import os

import numpy as np
import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from flliper.srt import formhp_expert_format as ef
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.quantization import int4_expert_layouts as il

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I = 2560, 640
CKPT = "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"


def i4_expert(seed, n_embd=H, n_ff=I):
    return k.synthetic_i4_expert(n_embd, n_ff, torch.Generator().manual_seed(seed))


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
    ef.set_current(None)
    k._reset_tier_kernel_for_tests()
    yield
    ef.set_current(None)
    k._reset_tier_kernel_for_tests()


@pytest.fixture
def int4():
    ef.set_current(ef.INT4G128)
    yield
    ef.set_current(None)


# ---------------------------------------------------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------------------------------------------------
def test_i4_kernel_is_fp32_close_to_the_float64_oracle_and_the_nvfp4_decode_is_not():
    e = i4_expert(3)
    assert (e.sg, e.su, e.sd) == (1.0, 1.0, 1.0)
    x = xbf(5, seed=1)
    ref = k.expert_forward_ggml_i4_float64(e, x)
    got = k.expert_forward_single(e, x, k.KERNEL_W4A16_I4).double().numpy()
    assert k._rel_l2(got, ref) < 1e-6, k._rel_l2(got, ref)
    with np.errstate(all="ignore"):
        wrong = np.nan_to_num(k.expert_forward_single(e, x, k.KERNEL_W4A16).double().numpy(), nan=1e30, posinf=1e30, neginf=-1e30)
    assert k._rel_l2(wrong, ref) > 1e-2


def test_oracle_is_the_native_dequant():
    """The ggml-i4 oracle == the native (checkpoint-form) dequant: the converter and both oracles agree to the bit."""
    g = torch.Generator().manual_seed(4)
    w = torch.randint(0, 256, (32, 256 // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand(32, 2, generator=g) * 0.03).to(torch.float16)
    blocks = il.native_to_ggml_i4(w, s)
    assert np.array_equal(k.ggml_i4_dequant_float64(blocks), il.dequant_native_i4_float64(w, s).numpy())


def test_every_weight_decodes_exactly():
    """One-hot activations read single weights out of the kernel (fma with zeros is exact): every (row, column) weight the i4
    kernel uses IS (nibble - 8) x the fp16 scale, bit for bit -- all 16 codes, subnormal / zero / large scales."""
    n, rows = 128, 24
    g = torch.Generator().manual_seed(5)
    w = torch.randint(0, 256, (rows, n // 2), dtype=torch.uint8, generator=g)
    w[0, :8] = torch.arange(0, 256, 32, dtype=torch.uint8) | torch.arange(0, 16, 2, dtype=torch.uint8)  # every nibble
    s = (torch.rand(rows, 1, generator=g) * 0.05).to(torch.float16)
    s[1, 0], s[2, 0], s[3, 0] = 3.0e-6, 0.0, 61440.0   # fp16 subnormal, zero, near fp16 max
    blocks = il.native_to_ggml_i4(w, s)
    eye = torch.eye(n, dtype=torch.float32).contiguous()
    out = torch.empty(n, rows, dtype=torch.float32)
    k.lib().formhp_down_rows_f32_i4(blocks.data_ptr(), (n // 64) * 36, n, 1.0, eye.data_ptr(), n, n, out.data_ptr(), rows, 0, rows,
                                    0, 3)
    want = il.dequant_native_i4_float64(w, s).to(torch.float32).T.contiguous()
    assert torch.equal(out, want)   # value-equal; the dead group's (-8) x 0 = -0 reads back as fma(-0, 1, +0) = +0
    nz = want != 0
    assert torch.equal(bits(out)[nz], bits(want)[nz])


@pytest.mark.parametrize("pf,r1", [(0, 3), (1024, 3), (0, 1), (512, 9)])
def test_i4_one_result_per_row_and_token_over_every_grouping(pf, r1):
    e = i4_expert(7)
    x = xbf(9, seed=2)
    ref = k.expert_forward_single(e, x, k.KERNEL_W4A16_I4, pf=0, r1_min_nt=3)
    got = k.expert_forward_single(e, x, k.KERNEL_W4A16_I4, pf=pf, r1_min_nt=r1)
    assert torch.equal(bits(got), bits(ref))
    for t in range(9):
        assert torch.equal(bits(k.expert_forward_single(e, x[t:t + 1], k.KERNEL_W4A16_I4)), bits(ref[t:t + 1]))
    for a, b in ((0, 2), (2, 5), (5, 8)):
        assert torch.equal(bits(k.expert_forward_single(e, x[a:b], k.KERNEL_W4A16_I4)), bits(ref[a:b]))


def test_i4_row_slices_cut_anywhere_give_the_same_rows():
    L = k.lib()
    e = i4_expert(9)
    x = xbf(2, seed=3)
    gu_row = (H // 64) * 36
    full = torch.empty(2, I)
    L.formhp_gu_rows_f32_i4(e.gu.data_ptr(), gu_row, I * gu_row, H, e.sg, e.su, x.data_ptr(), H, 2, full.data_ptr(), I, 0, I, 0, 3)
    part = torch.full((2, I), float("nan"))
    for r0, r1 in ((0, 3), (3, 4), (4, 11), (11, 333), (333, I)):
        L.formhp_gu_rows_f32_i4(e.gu.data_ptr(), gu_row, I * gu_row, H, e.sg, e.su, x.data_ptr(), H, 2, part.data_ptr(), I, r0, r1,
                                1024, 3)
    assert torch.equal(bits(part), bits(full))
    dn_row = (I // 64) * 36
    out = torch.empty(2, H)
    L.formhp_down_rows_f32_i4(e.down.data_ptr(), dn_row, I, e.sd, full.data_ptr(), I, 2, out.data_ptr(), H, 0, H, 0, 3)
    part = torch.full((2, H), float("nan"))
    for r0, r1 in ((0, 1), (1, 6), (6, 7), (7, 1001), (1001, H)):
        L.formhp_down_rows_f32_i4(e.down.data_ptr(), dn_row, I, e.sd, full.data_ptr(), I, 2, part.data_ptr(), H, r0, r1, 0, 3)
    assert torch.equal(bits(part), bits(out))


def test_i4_selftest_passes():
    ok, why = k.w4a16_i4_selftest()
    assert ok, why
    assert "i4 rel_l2_vs_fp64" in why


# ---------------------------------------------------------------------------------------------------------------------
# the pool path (kernel 3 in the group's knob)
# ---------------------------------------------------------------------------------------------------------------------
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
def test_i4_pool_runs_are_the_single_thread_kernel(int4, knobs):
    ex = [i4_expert(20 + i) for i in range(3)]
    xs = [xbf(t, seed=30 + t) for t in (1, 4, 7)]
    want = [k.expert_forward_single(e, x, k.KERNEL_W4A16_I4) for e, x in zip(ex, xs)]
    for pools in (1, 2):
        with _tier(pools=pools, **knobs) as t:
            assert t.knobs["kernel"] == k.KERNEL_W4A16_I4
            got = t.run(list(zip(t.place(ex), xs)))
        for g_, w_ in zip(got, want):
            assert torch.equal(bits(g_), bits(w_)), (pools, knobs)


def test_i4_arith_selftest_passes_in_the_pool_path(int4):
    with _tier() as t:
        ok, why = T.arith_selftest(t)
    assert ok, why
    assert "kernel 3 (w4a16_i4)" in why and "bit-equal" in why


def test_knobs_refuse_a_kernel_of_the_wrong_block_layout(int4):
    with _tier() as t:
        for bad in (k.KERNEL_W4A16, k.KERNEL_Q8_FAST, k.KERNEL_Q8_BASALT):
            with pytest.raises(k.FormhpCpuInt4Unavailable):
                t.set_knobs(kernel=bad)
        assert t.set_knobs(kernel=k.KERNEL_W4A16_I4)["kernel"] == k.KERNEL_W4A16_I4
    ef.set_current(ef.NVFP4)
    k._reset_tier_kernel_for_tests()
    with _tier() as t:
        with pytest.raises(ValueError):
            t.set_knobs(kernel=k.KERNEL_W4A16_I4)


def _door_run(ex, x, ids, w):
    from flliper.srt.layers.moe.formhp_door_runtime import Geom, TierCall

    R, K = ids.shape
    E = len(ex)
    with _tier() as t:
        assert t.knobs["kernel"] == k.KERNEL_W4A16_I4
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


def test_i4_door_adapter_body_is_the_kernel_plus_the_combine(int4):
    ex = [i4_expert(40 + i) for i in range(3)]
    x, ids, w = _window()
    out = _door_run(ex, x, ids, w)
    ys = [k.expert_forward_single(e, x.float(), k.KERNEL_W4A16_I4).double() for e in ex]
    for r in range(ids.shape[0]):
        want = torch.zeros(H, dtype=torch.float64)
        for j in range(ids.shape[1]):
            if ids[r, j] >= 0:
                want = (want + w[r, j].double() * ys[int(ids[r, j])][r]).float().double()
        assert torch.allclose(out[r].double(), want, rtol=1e-6, atol=1e-7), r
    assert torch.equal(out[2], torch.zeros(H))


# ---------------------------------------------------------------------------------------------------------------------
# the zero-copy assist (host build of formhp_zc_math.cuh, a16 = mode 1 | ZC_WFMT_I4 << 8)
# ---------------------------------------------------------------------------------------------------------------------
def test_assist_host_build_is_the_i4_door_bit_for_bit(int4):
    from flliper.srt.layers.moe import formhp_zc as Z

    ex = [i4_expert(60 + i) for i in range(3)]
    x, ids, w = _window(seed=4)
    door = _door_run(ex, x, ids, w)
    sim, rc = Z._sim_total(Z.sim_lib(), x, ids.numpy(), w, ex, 3, H, I, Z.zc_word(1, Z.ZC_WFMT_I4))
    assert rc == 0
    assert torch.equal(bits(sim), bits(door)), float((sim - door).abs().max())
    # the NVFP4 decode on the same bytes is NOT the door
    wrong, _ = Z._sim_total(Z.sim_lib(), x, ids.numpy(), w, ex, 3, H, I, Z.zc_word(1, Z.ZC_WFMT_NVFP4))
    assert not torch.equal(bits(wrong), bits(door))


@pytest.mark.parametrize("n,which", [(H, "gu"), (I, "down")])
def test_assist_i4_dot_unit_equals_the_kernel_row(n, which):
    from flliper.srt.layers.moe import formhp_zc as Z

    S = Z.sim_lib()
    e = i4_expert(77)
    mat = e.gu if which == "gu" else e.down
    rows = int(mat.shape[0])
    x = xbf(1, n=n, seed=8)
    raw = torch.empty(1, rows)
    k.lib().formhp_down_rows_f32_i4(mat.data_ptr(), (n // 64) * 36, n, 1.0, x.data_ptr(), n, 1, raw.data_ptr(), rows, 0, rows, 0, 3)
    for r in (0, 1, 17, rows // 2 + 3, rows - 1):
        d = S.formhp_zc_sim_row_dot_a16_i4(mat[r].contiguous().data_ptr(), n // 64, x[0].data_ptr())
        assert np.float32(d) == np.float32(raw[0, r].item()), r


def test_assist_arith_enum_follows_the_format(int4):
    from flliper.srt.layers.moe import formhp_zc as Z

    assert Z.ZcArgs.a16.offset == Z.ZcArgs.n_ent.offset + 4 and Z.ZcSlotArgs.a16.offset == Z.ZcSlotArgs.z_max.offset + 4
    assert Z.zc_wfmt() == Z.ZC_WFMT_I4 and Z.zc_a16() is True
    assert Z.sim_lib().formhp_zc_sim_wfmt_i4() == Z.ZC_WFMT_I4
    assert Z.zc_word(1, Z.ZC_WFMT_I4) == 0x101 and Z.zc_word(2, Z.ZC_WFMT_I4) == 0x102
    with pytest.raises(Z.ZcUnavailable):
        Z.zc_word(0, Z.ZC_WFMT_I4)          # no Q8_0 row dot on ggml-i4
    assert Z.arith_code(True) == Z.ZC_ARITH_A16 | (1 << 8)   # the board word carries the format: a 3080 on NVFP4 rows never goes READY
    ef.set_current(ef.NVFP4)
    assert Z.zc_wfmt() == Z.ZC_WFMT_NVFP4
    assert Z.zc_word(1, Z.zc_wfmt()) == 1 and Z.zc_word(0, Z.zc_wfmt()) == 0 and Z.zc_word(2, Z.zc_wfmt()) == 2   # NVFP4 words unchanged
    assert Z.arith_code(True) == Z.ZC_ARITH_A16 and Z.arith_code(False) == Z.ZC_ARITH_A8


# ---------------------------------------------------------------------------------------------------------------------
# the decision
# ---------------------------------------------------------------------------------------------------------------------
def test_int4_format_selects_kernel_3_and_keeps_the_prefill_cpu_share(int4, monkeypatch):
    from flliper.srt.layers.moe import formhp_pfhyb as HY
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as PS

    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PREFILL_CPU_SPLIT", raising=False)
    assert k.tier_kernel() == k.KERNEL_W4A16_I4 and k.tier_is_w4a16()
    assert "i4 selftest=PASSED" in k.tier_kernel_why()
    assert T.CpuTier.default_knobs()["kernel"] == k.KERNEL_W4A16_I4
    assert HY.enabled() and PS.split_enabled()


def test_the_decision_follows_the_format():
    assert k.tier_kernel() == k.KERNEL_W4A16          # NVFP4 until the construction sets the format
    ef.set_current(ef.INT4G128)
    assert k.tier_kernel() == k.KERNEL_W4A16_I4       # no stale NVFP4 kernel on ggml-i4 blocks
    ef.set_current(ef.NVFP4)
    assert k.tier_kernel() == k.KERNEL_W4A16
    assert k.kernel_for_format("int4g128") == k.KERNEL_W4A16_I4 and k.kernel_for_format("nvfp4") == k.KERNEL_W4A16


@pytest.mark.parametrize("env", [{"FLLIPER_FORMHP_CPU_W4A16": "0"},
                                 {"FLLIPER_FORMHP_CPU_W4A16": "0", "FLLIPER_FORMHP_CPU_KERNEL": "0"},
                                 {"FLLIPER_FORMHP_CPU_ARITH": "q8"}])
def test_int4_notaus_refuses_instead_of_q8(int4, monkeypatch, env):
    from flliper.srt.layers.moe import formhp_pfhyb as HY
    from flliper.srt.layers.moe import formhp_zc as Z

    for a, b in env.items():
        monkeypatch.setenv(a, b)
    for fn in (k.tier_kernel, k.tier_is_w4a16, Z.zc_a16, T.CpuTier.default_knobs, HY.enabled):
        with pytest.raises(k.FormhpCpuInt4Unavailable, match="int4g128"):
            fn()
    assert "refused" in k.tier_kernel_why()


def test_int4_failed_selftest_refuses_named(int4, monkeypatch):
    monkeypatch.setattr(k, "w4a16_i4_selftest", lambda: (False, "forced"))
    for _ in range(2):   # cached: the refusal repeats, never turns into a kernel
        with pytest.raises(k.FormhpCpuInt4Unavailable, match="i4 selftest=FAILED"):
            k.tier_kernel()
    assert k.tier_kernel_why() == "i4 selftest=FAILED(forced)"


def test_nvfp4_decision_unchanged(monkeypatch):
    assert k.tier_kernel() == k.KERNEL_W4A16
    k._reset_tier_kernel_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_W4A16", "0")
    assert k.tier_kernel() == k.KERNEL_Q8_FAST   # the NVFP4 A/B Notaus still exists
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_W4A16")
    k._reset_tier_kernel_for_tests()
    monkeypatch.setattr(k, "w4a16_selftest", lambda: (False, "forced"))
    with pytest.raises(k.FormhpW4A16Failed):     # formhp-zca16-1029 (Q1 MUSS 4): a failed W4A16 self-test stops, no int8
        k.tier_kernel()


# ---------------------------------------------------------------------------------------------------------------------
# a real expert of the Minachist checkpoint
# ---------------------------------------------------------------------------------------------------------------------
def _real_expert(layer, expert):
    from safetensors import safe_open

    with open(os.path.join(CKPT, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    projs = []
    for p in ("gate_proj", "up_proj", "down_proj"):
        base = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{p}"
        with safe_open(os.path.join(CKPT, wm[base + ".weight_packed"]), framework="pt") as f:
            wp = f.get_tensor(base + ".weight_packed")
        with safe_open(os.path.join(CKPT, wm[base + ".weight_scale"]), framework="pt") as f:
            sc = f.get_tensor(base + ".weight_scale")
        projs.append((il.packed_int32_to_native(wp), sc.contiguous()))
    return projs


@pytest.mark.skipif(not os.path.isdir(CKPT), reason="Minachist INT4 checkpoint not present")
@pytest.mark.parametrize("layer,expert", [(0, 0), (23, 311), (47, 511)])
def test_real_checkpoint_expert(layer, expert):
    from flliper.srt.layers.moe import formhp_zc as Z

    projs = _real_expert(layer, expert)
    (gw, gs), (uw, us), (dw, ds) = projs
    assert gw.shape == (I, H // 2) and gs.shape == (I, H // 128) and gs.dtype == torch.float16
    assert dw.shape == (H, I // 2) and ds.shape == (H, I // 128)
    e = k.expert_from_int4_projections(*projs)
    assert e.n_embd == H and e.n_ff == I and (e.sg, e.su, e.sd) == (1.0, 1.0, 1.0)
    # the ggml-i4 weights ARE the checkpoint's (native dequant, independent of the converter)
    wgu = k.ggml_i4_dequant_float64(e.gu)
    assert np.array_equal(wgu[:I], il.dequant_native_i4_float64(gw, gs).numpy())
    assert np.array_equal(wgu[I:], il.dequant_native_i4_float64(uw, us).numpy())
    assert np.array_equal(k.ggml_i4_dequant_float64(e.down), il.dequant_native_i4_float64(dw, ds).numpy())
    x = xbf(6, seed=layer + 1, scale=1.0)
    ref = k.expert_forward_ggml_i4_float64(e, x)
    got = k.expert_forward_single(e, x, k.KERNEL_W4A16_I4)
    rel = k._rel_l2(got.double().numpy(), ref)
    assert rel < 1e-6, rel
    # the assist's host build on the real expert: one item, every token routed to it with weight 1
    ids = torch.zeros(6, 1, dtype=torch.int32)
    w = torch.ones(6, 1, dtype=torch.float32)
    sim, rc = Z._sim_total(Z.sim_lib(), x.to(torch.bfloat16), ids.numpy(), w, [e], 1, H, I, Z.zc_word(1, Z.ZC_WFMT_I4))
    assert rc == 0
    assert torch.equal(bits(sim), bits(got))   # 1 x y is exact: the combine adds nothing
