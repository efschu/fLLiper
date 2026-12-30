# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-wna8-1031: the Marlin fit of CompressedTensorsWNA16 (schemes/wna16_marlin_fit.py).

Boot dkrnfint4bbar1sw310311415: 96 x "WNA16-NBIT: 8-bit 10240x320 not Marlin-shaped (... min_thread_k = 128 ...) -> native" --
Minachist's INT8 g64 hyper-connection up-mixers. The JIT Marlin kernel's own limit is min_thread_k = 64 (marlin.cuh), so the fit
runs them on GPTQ-Marlin as they are, and pads only shapes no thread config takes.

CPU only (no card in this suite; the GPU self-test runs at load on the metal and logs WNA16-MARLIN-FIT SELFTEST):

* the plan: Minachist's 10240 x 320 needs NO padding; every plan satisfies the kernel's config rule; refusals are named;
* the zero padding is exact: the padded checkpoint tensors dequantize (the native reference ``dequant_ref``) to the original
  weight in the corner and to exact zeros elsewhere (symmetric and zero point);
* the Marlin tensors ``build_marlin`` produces (repack = the numpy reference layout of this tree) decode back to the padded codes
  and the padded scales in the Marlin scale dtype;
* the scheme takes the fit for the refused shape, keeps the checkpoint tensors as loaded (fp16 scales), and without a CUDA device
  hands them to the native route untouched; with the switch off it is the 31.10. native route;
* the planner books the padding from the checkpoint headers (Minachist: 97 fitted layers, 0 B padding).
"""

from __future__ import annotations

import logging
import types
import os

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_marlin_fit as mf  # noqa: E402
from flliper.srt.layers.quantization import wna16_nbit_triton as nb  # noqa: E402

CKPT = os.environ.get(
    "FLLIPER_TEST_MINACHIST_CKPT",
    "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp",
)


def _kernel_takes(p: mf.FitPlan) -> bool:
    """gptq_marlin.cuh is_valid_config over this tree's thread configs (small + large batch) at (K', N')."""
    cfgs = [(128, 128), (64, 128), (128, 64), (64, 256)]
    return any(p.k_pad % tk == 0 and p.n_pad % tn == 0 for tk, tn in cfgs) and (p.group == -1 or p.k_pad % p.group == 0)


def test_minachist_hc_up_mixer_needs_no_padding():
    p, why = mf.plan_fit(8, 10240, 320, 64, symmetric=True)
    assert why == "" and p is not None and not p.padded and p.pad_bytes() == 0
    assert _kernel_takes(p)
    assert mf.precision_label(p) == "w8a16-marlin(fit)"


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [-1, 32, 64, 128])
@pytest.mark.parametrize("n", [64, 96, 320, 1000, 10240])
@pytest.mark.parametrize("k", [64, 128, 192, 320, 640, 2496])
def test_every_plan_is_a_kernel_shape_and_minimal_side(bits, group, n, k):
    p, why = mf.plan_fit(bits, n, k, group, symmetric=True)
    if group != -1 and k % group:
        assert p is None and "multiple of the group" in why
        return
    assert p is not None, why
    assert p.n_pad >= n and p.k_pad >= k and p.n_pad % 64 == 0 and p.k_pad % 64 == 0
    assert _kernel_takes(p), p
    assert p.n_pad - n < 128 and p.k_pad - k < 128, p
    assert p.pad_bytes() >= 0 and (p.pad_bytes() == 0) == (not p.padded)


def test_refusals_are_named():
    assert mf.plan_fit(6, 10240, 2560, 64)[1].startswith("6-bit has no Marlin type")
    assert "act-order" in mf.plan_fit(4, 1024, 320, 64, act_order=True)[1]
    assert "group 48" in mf.plan_fit(4, 1024, 384, 48)[1]
    assert "kU8" in mf.plan_fit(8, 1024, 320, 64, symmetric=False)[1]
    assert "words" in mf.plan_fit(4, 1024, 300, -1)[1]


def _codes_scales(n, k, bits, group, sym, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 1 << bits, (n, k), generator=g, dtype=torch.int32)
    ng = 1 if group == -1 else k // group
    scale = (torch.rand((n, ng), generator=g) * 0.02 + 0.001).to(torch.float16)
    wp = nb.pack_codes_ref(codes, bits, nb.LAYOUT_WORD)
    zp = None
    if not sym:
        z = torch.randint(0, 1 << bits, (ng, n), generator=g, dtype=torch.int32)
        zp = nb.pack_codes_ref(z, bits, nb.LAYOUT_WORD).t().contiguous()  # [N*b/32, G]
    return codes, wp, scale, zp


@pytest.mark.parametrize("bits,group,sym,n,k", [
    (8, 64, True, 320, 320), (8, -1, True, 100 - 4, 320), (4, 32, True, 320, 320), (4, 64, False, 200, 192),
    (4, 128, True, 96, 128), (8, 128, True, 10240 // 16, 384),
])
def test_zero_padding_is_exact(bits, group, sym, n, k):
    p, why = mf.plan_fit(bits, n, k, group, symmetric=sym)
    assert p is not None, why
    _c, wp, scale, zp = _codes_scales(n, k, bits, group, sym)
    w0 = nb.dequant_ref(wp, scale, bits=bits, k=k, group=group, layout=nb.LAYOUT_WORD, zero_point=zp, zp_layout=nb.LAYOUT_WORD)
    wpp = mf.pad_packed(wp, p)
    sp = mf.pad_scales(scale, p, torch.float16)
    zpp = mf.pad_zeros(zp, p) if zp is not None else None
    w1 = nb.dequant_ref(wpp, sp, bits=bits, k=p.k_pad, group=group, layout=nb.LAYOUT_WORD, zero_point=zpp,
                        zp_layout=nb.LAYOUT_WORD)
    assert torch.equal(w1[:n, :k], w0)
    assert torch.count_nonzero(w1[n:]) == 0 and torch.count_nonzero(w1[:, k:]) == 0
    # the padded codes are the type's zero even with a NONZERO scale (double safety)
    pc = nb.unpack_codes_ref(wpp, bits, p.k_pad, nb.LAYOUT_WORD)
    zc = mf.zero_code(bits, sym)
    assert bool((pc[n:] == zc).all()) and bool((pc[:, k:] == zc).all())


def _ref_repack(src, perm, size_k, size_n, bits):
    """GPTQ int32 [K*b/32, N] -> Marlin int32 via this tree's numpy reference layout (what gptq_marlin_repack produces)."""
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    pf, mask = 32 // bits, (1 << bits) - 1
    vals = torch.stack([(src.to(torch.int64) >> (bits * i)) & mask for i in range(pf)], 1)   # [K/pf, pf, N]
    codes = vals.reshape(size_k, size_n)
    return mu.marlin_weights(codes, size_k, size_n, bits, mu.get_weight_perm(bits, is_a_8bit=False), is_a_8bit=False)


@pytest.mark.parametrize("bits,group,sym,n,k", [(8, 64, True, 192, 320), (4, 32, True, 320, 320), (4, 64, False, 192, 192)])
def test_build_marlin_decodes_to_the_padded_checkpoint(bits, group, sym, n, k):
    from flliper.jit_kernel import marlin_w4a8_utils as mu
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    p, why = mf.plan_fit(bits, n, k, group, symmetric=sym)
    assert p is not None, why
    codes, wp, scale, zp = _codes_scales(n, k, bits, group, sym, seed=3)
    t = mf.build_marlin(p, wp, scale, zp, torch.bfloat16, repack=_ref_repack)
    back = mu.marlin_unpack_weights(t.w, p.k_pad, p.n_pad, bits, mu.get_weight_perm(bits, is_a_8bit=False), is_a_8bit=False)
    want = torch.full((p.k_pad, p.n_pad), mf.zero_code(bits, sym), dtype=torch.int64)
    want[:k, :n] = codes.t().to(torch.int64)
    assert torch.equal(back.to(torch.int64), want)
    perm, perm1 = get_scale_perms()
    pr = perm if (group != -1 and group < p.k_pad) else perm1
    inv = torch.empty_like(torch.tensor(pr))
    inv[torch.tensor(pr)] = torch.arange(len(pr))
    s_back = t.s.reshape(-1, len(pr))[:, inv].reshape(p.groups_pad, p.n_pad)
    s_want = torch.zeros((p.groups_pad, p.n_pad), dtype=torch.bfloat16)
    s_want[: p.groups, :n] = scale.t().to(torch.bfloat16)
    assert torch.equal(s_back, s_want)
    if not sym:
        assert t.zp.numel() == p.groups_pad * p.n_pad * bits // 32


def _scheme_layer(n, k, bits, group, monkeypatch, fit_on=True):
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    monkeypatch.setenv("FLLIPER_WNA16_MARLIN_FIT", "1" if fit_on else "0")
    s = CompressedTensorsWNA16(strategy="group", num_bits=bits, group_size=group, symmetric=True)
    layer = torch.nn.Module()
    s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                     params_dtype=torch.bfloat16, weight_loader=None)
    return s, layer


def test_scheme_takes_the_fit_and_keeps_the_checkpoint_until_the_selftest(monkeypatch, caplog):
    n, k = 10240, 320
    s, layer = _scheme_layer(n, k, 8, 64, monkeypatch)
    assert s.fit is not None and not s.fit.padded and not s.native
    assert s.precision_label(layer) == "w8a16-marlin(fit)"
    _c, wp, scale, _zp = _codes_scales(n, k, 8, 64, True, seed=7)
    layer.weight_packed.load_column_parallel_weight(wp, tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(scale, tp_rank=0)
    assert layer.weight_scale.dtype == torch.float16  # adopted as in the checkpoint (the native route's parameters)
    with caplog.at_level(logging.WARNING):
        s.process_weights_after_loading(layer)
    # no CUDA device here: the native route takes the untouched checkpoint tensors, by name
    assert s.fit is None and s.native
    assert "WNA16-MARLIN-FIT -> native" in caplog.text and "no CUDA device" in caplog.text
    assert torch.equal(layer.weight_packed.data, wp) and torch.equal(layer.weight_scale.data, scale)
    assert s.precision_label(layer).startswith("w8a16-native(")


def test_switch_off_is_the_native_route(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        s, _layer = _scheme_layer(10240, 320, 8, 64, monkeypatch, fit_on=False)
    assert s.fit is None and s.native
    assert "Marlin fit refused (FLLIPER_WNA16_MARLIN_FIT=0) -> native" in caplog.text


def test_marlin_shaped_layer_is_untouched(monkeypatch):
    s, layer = _scheme_layer(320, 10240, 8, 64, monkeypatch)  # the down-mixer: Marlin-shaped, the stock route
    assert s.fit is None and not s.native and hasattr(s, "kernel_config")


def test_planner_books_padding_from_headers():
    cfg = {"config_groups": {"g": {"targets": ["m.a", "re:.*b$"], "weights": {"num_bits": 4, "group_size": 32, "symmetric": True,
                                                                              "strategy": "group"}}}, "ignore": []}
    rows = [("m.a.weight_packed", [320, 320 * 4 // 32], "I32"), ("m.b.weight_packed", [10240, 2560 * 4 // 32], "I32"),
            ("m.c.weight_packed", [320, 40], "I32")]
    pad, fitted, padded = mf.pad_rows(rows, cfg)
    p, _ = mf.plan_fit(4, 320, 320, 32)
    assert (fitted, padded) == (1, 1) and pad == p.pad_bytes() == (384 - 320) * 320 // 2 + (384 - 320) * 10 * 2


@pytest.mark.skipif(not os.path.exists(os.path.join(CKPT, "config.json")), reason="Minachist checkpoint not on this host")
def test_minachist_checkpoint_census():
    pad, fitted, padded = mf.pad_bytes_from_checkpoint(CKPT)
    assert (pad, padded) == (0, 0)
    assert fitted == 97  # 48 layers x {attn, mlp} input_mix_weight_up + the model-level mixer's, all 10240 x 320 INT8 g64


# ============================================================================== formhp-hcmix-1031 (review 3, M1 / M2)
class _FakeCuda:
    """a tensor stand-in whose device says ``cuda`` (finalize decides on ``wp.device.type`` before it touches a value; the Marlin builder is mocked)"""

    def __init__(self, dtype):
        self.device = types.SimpleNamespace(type="cuda", index=0)
        self.dtype = dtype
        self.data = self


def _finalize_rig(monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W
    from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_nbit_native as nn_

    plan, why = mf.plan_fit(8, 10240, 320, 64, symmetric=True)
    assert plan is not None, why
    monkeypatch.setattr(W, "dense_repack_outside_pool_armed", lambda: False)
    natives = []
    monkeypatch.setattr(nn_, "finalize_native", lambda sch, lay: natives.append((sch, lay)))
    mf._VERDICT.clear()

    def layer():
        sch = types.SimpleNamespace(fit=plan, native=False, quant_type=None, _fit_act_dtype=torch.bfloat16)
        lay = types.SimpleNamespace(weight_packed=_FakeCuda(torch.int32), weight_scale=_FakeCuda(torch.float16))
        return sch, lay

    return plan, layer, natives


@pytest.mark.parametrize("exc", [RuntimeError("Invalid thread config: [thread_m_blocks = 1, thread_k = 64, thread_n = 64] for MKN = [1, 320, 10240]"),
                                 ValueError("marlin fit: weight_scale (1, 1) for 10240 x 5 groups")])
def test_m1_a_kernel_exception_is_a_named_verdict_and_the_layer_runs_native(monkeypatch, caplog, exc):
    """review 3 M1: finalize -> _build -> build_marlin / selftest had no try/except -- 'Invalid thread config' aborted the BOOT instead of falling
    back. Now: verdict (False, 'exception: ...') for the signature, named in the log, native for this layer and (no second attempt) for the next."""
    plan, layer, natives = _finalize_rig(monkeypatch)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise exc

    monkeypatch.setattr(mf, "build_marlin", boom)
    s1, l1 = layer()
    with caplog.at_level(logging.INFO):
        mf.finalize(s1, l1)
    assert s1.fit is None and s1.native and natives == [(s1, l1)]
    (verdict,) = mf._VERDICT.values()
    assert verdict[0] is False and verdict[1].startswith(f"exception: {type(exc).__name__}: ") and str(exc) in verdict[1]
    assert "WNA16-MARLIN-FIT SELFTEST FAILED" in caplog.text and str(exc) in caplog.text
    assert "WNA16-MARLIN-FIT -> native" in caplog.text
    s2, l2 = layer()
    mf.finalize(s2, l2)  # same signature: native by the stored verdict, the kernel is not asked again
    assert s2.native and len(calls) == 1 and natives[-1] == (s2, l2)


def test_m1_a_selftest_exception_is_the_same_verdict(monkeypatch, caplog):
    plan, layer, natives = _finalize_rig(monkeypatch)
    monkeypatch.setattr(mf, "build_marlin", lambda *a, **k: object())

    def selftest_boom(*a, **k):
        raise RuntimeError("Invalid thread config in the self-test launch")

    monkeypatch.setattr(mf, "selftest", selftest_boom)
    s, l = layer()
    with caplog.at_level(logging.INFO):
        mf.finalize(s, l)
    assert s.native and s.fit is None and natives == [(s, l)]
    assert "Invalid thread config in the self-test launch" in caplog.text


def test_m1_cuda_error_is_not_swallowed(monkeypatch):
    """the context is gone after 'CUDA error' -- falling back to native on a dead context would hide it; it propagates, no verdict is stored"""
    plan, layer, natives = _finalize_rig(monkeypatch)

    def dead(*a, **k):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(mf, "build_marlin", dead)
    s, l = layer()
    with pytest.raises(RuntimeError, match="CUDA error"):
        mf.finalize(s, l)
    assert natives == [] and not mf._VERDICT and not s.native


def test_m1_a_later_layers_failure_does_not_poison_a_passed_signature(monkeypatch, caplog):
    plan, layer, natives = _finalize_rig(monkeypatch)
    s, l = layer()
    sig = mf._signature(plan, l.weight_scale, torch.bfloat16, l.weight_packed.device)
    mf._VERDICT[sig] = (True, "worst 0.1 x tolerance")

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory (the transient of the repack)")

    monkeypatch.setattr(mf, "build_marlin", boom)
    with caplog.at_level(logging.INFO):
        mf.finalize(s, l)
    assert s.native and natives == [(s, l)] and mf._VERDICT[sig] == (True, "worst 0.1 x tolerance")
    assert "WNA16-MARLIN-FIT BUILD FAILED" in caplog.text


# ---- M2: the self-test reference in row blocks -------------------------------------------------------------------------------
def _selftest_rig(monkeypatch, bits, group, sym, n, k, damage_col=None):
    """a plan + checkpoint tensors; ``apply_marlin_fit`` is replaced by the exact dequant matmul rounded to bf16 (what a correct kernel
    returns within the tolerance), optionally with one damaged output column"""
    p, why = mf.plan_fit(bits, n, k, group, symmetric=sym)
    assert p is not None, why
    _c, wp, scale, zp = _codes_scales(n, k, bits, group, sym, seed=11)
    W = nb.dequant_ref(wp, scale, bits=bits, k=k, group=group, layout=nb.LAYOUT_WORD, zero_point=zp, zp_layout=nb.LAYOUT_WORD)

    def fake_apply(plan, t, wtype, x, bias):
        y = (x.double() @ W.t()).to(torch.bfloat16)
        if damage_col is not None:
            y[:, damage_col] = y[:, damage_col] * 1.5 + 0.25
        return y

    monkeypatch.setattr(mf, "apply_marlin_fit", fake_apply)
    return p, wp, scale, zp


@pytest.mark.parametrize("bits,group,sym,n,k", [(8, 64, True, 4096, 320), (4, 64, False, 1024, 192), (4, 32, True, 1000, 64)])
def test_m2_blocked_selftest_gives_the_whole_layer_verdict_and_bounds_the_reference(monkeypatch, bits, group, sym, n, k):
    p, wp, scale, zp = _selftest_rig(monkeypatch, bits, group, sym, n, k)
    seen = []
    real = nb.dequant_ref
    monkeypatch.setattr(nb, "dequant_ref", lambda packed, *a, **kw: seen.append(int(packed.shape[0])) or real(packed, *a, **kw))
    whole = mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16, block_rows=0)
    assert seen == [n]  # 0 = the former form: one [N, K] reference
    seen.clear()
    blocked = mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16, block_rows=256)
    assert whole[0] is True and blocked[0] is True, (whole, blocked)
    assert len(seen) == -(-n // 256) and max(seen) <= 256 and sum(seen) == n
    # a damaged output column in the LAST block is found, and the message names its rows
    p, wp, scale, zp = _selftest_rig(monkeypatch, bits, group, sym, n, k, damage_col=n - 3)
    bad_whole = mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16, block_rows=0)
    bad_blocked = mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16, block_rows=256)
    assert bad_whole[0] is False and bad_blocked[0] is False
    assert f"..{n}" in bad_blocked[1] and "x tolerance" in bad_blocked[1]


def test_m2_default_block_is_2048_rows_and_env_zero_is_one_block(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS", raising=False)
    assert mf.selftest_block_rows() == 2048 == envs.FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS.get()
    p, wp, scale, zp = _selftest_rig(monkeypatch, 8, 64, True, 4608, 128)
    seen = []
    real = nb.dequant_ref
    monkeypatch.setattr(nb, "dequant_ref", lambda packed, *a, **kw: seen.append(int(packed.shape[0])) or real(packed, *a, **kw))
    assert mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16)[0] is True
    assert seen == [2048, 2048, 512]
    monkeypatch.setenv("FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS", "0")
    seen.clear()
    assert mf.selftest(p, None, None, wp, scale, zp, torch.bfloat16)[0] is True and seen == [4608]
