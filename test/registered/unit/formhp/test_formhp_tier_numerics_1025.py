# SPDX-License-Identifier: Apache-2.0
"""Falsifier for the Form-B expert tier-numerics A/B (spec 6 WP13, spec 4).

CPU tensors only. Pins the pieces the harness stands on (NVFP4 reference
quantiser, the ggml block packing against the real ``gguf`` decoder, Q8_0),
then the A/B itself on a synthetic expert at small and at real NF shapes.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_tier_numerics as tn

gguf_quants = pytest.importorskip("gguf.quants")


def test_e2m1_grid_roundtrip_and_ties_go_even():
    vals = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]])
    t = tn.quantize_nvfp4_reference(vals, global_scale=1.0 / 1.0)
    # amax 6 -> block scale 1.0 (exact e4m3), so grid values map to themselves
    assert torch.equal(tn.dequantize_nvfp4(t).float(), vals)
    # exact ties between grid points: 0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0,
    # 1.75 -> 2.0, 2.5 -> 2.0, 3.5 -> 4.0, 5.0 -> 4.0 (even index wins)
    ties = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    t2 = tn.quantize_nvfp4_reference(ties, global_scale=1.0)
    got = tn.dequantize_nvfp4(t2)[0, :7].tolist()
    assert got == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]


def test_quantiser_refusals():
    with pytest.raises(tn.FormhpNumericsRefusal):
        tn.quantize_nvfp4_reference(torch.zeros(2, 20))
    with pytest.raises(tn.FormhpNumericsRefusal):
        tn.quantize_nvfp4_reference(torch.zeros(4))


def test_zero_block_stays_zero():
    t = tn.quantize_nvfp4_reference(torch.zeros(2, 64))
    assert float(tn.dequantize_nvfp4(t).abs().max()) == 0.0


def test_e4m3_byte_decodes_identically_in_gguf_for_all_positive_codes():
    # ue4m3 (ggml) == e4m3fn for positive values: the no-fold packing is exact
    from gguf.quants import NVFP4

    raw = np.arange(0, 0x7F, dtype=np.uint8)
    ggml = NVFP4.ue4m3_to_fp32(raw) * 2.0
    torch_vals = raw.view(np.uint8)
    tv = torch.from_numpy(torch_vals.copy()).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    assert np.array_equal(ggml, tv)


def test_ggml_packing_matches_reference_dequant_exactly_without_fold():
    g = torch.Generator().manual_seed(3)
    t = tn.quantize_nvfp4_reference(torch.randn(8, 128, generator=g) * 0.05)
    w_ggml, stats = tn.ggml_dequant_weights(t, fold_global=False)
    assert torch.allclose(w_ggml, tn.dequantize_nvfp4(t), rtol=0, atol=1e-12)
    assert stats.max_rel_scale_err == 0.0 and stats.flushed_to_zero == 0


def test_fold_costs_something_and_flushes_tiny_scales():
    g = torch.Generator().manual_seed(4)
    t = tn.quantize_nvfp4_reference(torch.randn(8, 128, generator=g) * 0.02)
    _, stats = tn.ggml_dequant_weights(t, fold_global=True)
    assert stats.max_rel_scale_err > 0.0
    assert stats.blocks == 8 * 128 // 16
    tiny = tn.quantize_nvfp4_reference(torch.randn(8, 128, generator=g) * 1e-4)
    _, st2 = tn.ggml_dequant_weights(tiny, fold_global=True)
    assert st2.flushed_to_zero > 0  # below the ue4m3 range: scale becomes 0


def test_ggml_k_constraint_is_named():
    t = tn.quantize_nvfp4_reference(torch.randn(2, 96))  # 96 % 64 != 0
    with pytest.raises(tn.FormhpNumericsRefusal, match="K % 64"):
        tn.nvfp4_to_ggml_blocks(t)


def test_q8_0_roundtrip_error_is_bounded():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 128, generator=g)
    y = tn._q8_0_roundtrip(x).float()
    # per-32-block step is amax/127; error <= half a step plus the fp16
    # rounding of the stored scale (<= amax * 2**-10)
    amax = x.reshape(-1, 32).abs().amax(dim=1, keepdim=True)
    err = (x.reshape(-1, 32) - y.reshape(-1, 32)).abs()
    assert bool((err <= amax / 127.0 / 2 + amax * 2.0 ** -10).all())
    with pytest.raises(tn.FormhpNumericsRefusal):
        tn._q8_0_roundtrip(torch.randn(2, 33))


def test_tiers_are_mutually_distinct_and_truth_is_closest_to_marlin():
    e = tn.make_synthetic_expert(256, 128, seed=1)
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(9))
    outs = {n: f(x, e) for n, f in tn._TIER_FN.items()}
    for a in outs:
        for b in outs:
            if a < b:
                assert not torch.equal(outs[a], outs[b]), (a, b)
    d = {n: tn.compare_formhp_tensors(outs["truth"], outs[n]).rel_l2
         for n in ("marlin_w4a16", "ggml_q8", "native_w4a4")}
    assert d["marlin_w4a16"] < d["ggml_q8"] < d["native_w4a4"]


def test_ab_gate_passes_on_synthetic_expert_small_and_real_shape():
    for hidden, inter in ((256, 128), (2560, 640)):
        e = tn.make_synthetic_expert(hidden, inter, seed=2)
        x = torch.randn(4, hidden, generator=torch.Generator().manual_seed(7))
        r = tn.expert_tier_ab(x, e)
        assert r.ok, r.reasons
        assert r.rows == 4 and len(r.pairs) == 11  # + the W4A16 CPU tier (formhp-cpuw4a16-1029): 2 decode pairs, 1 info
        assert r.pair("truth", "marlin_w4a16").delta.cosine > 0.9999
        assert r.pair("truth", "ggml_q8").delta.cosine > 0.9995
        nat = r.pair("truth", "native_w4a4").delta
        assert 0.97 < nat.cosine < 0.999  # W4A4 differs by design, not by bug
        assert nat.max_rel > 0.0 and np.isfinite(nat.max_rel)
        assert r.pair("truth", "ggml_q8_fold").kind == "info"
        js = r.as_dict()
        assert js["ok"] is True and len(js["pairs"]) == 11


def test_ab_gate_trips_on_a_broken_tier(monkeypatch):
    e = tn.make_synthetic_expert(256, 128, seed=2)
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(7))

    real = tn.expert_ggml_q8

    def broken(xx, ee):  # a CPU kernel that drops the second half of the output
        y = real(xx, ee).clone()
        y[:, y.shape[1] // 2:] = 0.0
        return y

    monkeypatch.setitem(tn._TIER_FN, "ggml_q8", broken)
    r = tn.expert_tier_ab(x, e)
    assert not r.ok
    assert any(s.startswith("LOW") and "ggml_q8" in s for s in r.reasons)
    # a floor above what Marlin achieves also trips, proving the floor is read
    monkeypatch.undo()
    assert not tn.expert_tier_ab(x, e, decode_cosine_min=0.9999999).ok


def test_fold_blowup_is_visible_in_the_report_not_gated():
    # tiny weights: folded ue4m3 scales flush to zero -> info pair collapses,
    # the unfolded decode tiers are unaffected and the gate stays ok
    e = tn.make_synthetic_expert(256, 128, seed=3, std=0.002)
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(11))
    r = tn.expert_tier_ab(x, e)
    assert r.ok
    assert r.scale_fold_gate_up.flushed_to_zero > 0
    assert r.pair("truth", "ggml_q8_fold").delta.cosine < 0.5


def test_check_x_refuses_wrong_shape_and_device_type():
    e = tn.make_synthetic_expert(256, 128, seed=0)
    with pytest.raises(tn.FormhpNumericsRefusal):
        tn.expert_marlin_w4a16(torch.randn(4, 255), e)
    with pytest.raises(tn.FormhpNumericsRefusal):
        tn.expert_native_w4a4(torch.randn(256), e)
