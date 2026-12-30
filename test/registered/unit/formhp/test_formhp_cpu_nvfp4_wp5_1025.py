# SPDX-License-Identifier: Apache-2.0
"""WP5 acceptance: CPU NVFP4 reference vs float64 oracle, on real tensors.

Design spec
row 5: read layer-0 expert 0..3 from the REAL safetensors checkpoint (a few
MiB via safe_open, never the 63 GiB) and require cosine >= 0.99999 against a
float64 dequant oracle for the three expert GEMMs at real shapes: fused
gate/up 2560 -> 1280 and down 640 -> 2560.

The synthetic half of the file runs without the checkpoint (CI-safe):
nibble convention, scale folding, the direction guard, and a small random
GEMM check that pins the reference arithmetic to a float64 matmul.
"""

from __future__ import annotations

import os
import unittest

import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

from flliper.srt.layers.moe.formhp_cpu_nvfp4 import (
    NVFP4_GROUP_SIZE,
    ExpertProjKtLayout,
    cosine_similarity_flat,
    dequant_from_kt_layout,
    dequant_modelopt_float64,
    expert_forward_reference,
    fold_nvfp4_scales,
    fuse_gate_up,
    kt_layout_from_modelopt,
    load_expert_projection,
    load_layer_experts_kt_layout,
    nvfp4_gemm_reference,
    unpack_nvfp4_weights,
)

CKPT = os.environ.get(
    "FLLIPER_FORMHP_CKPT",
    "/models/Qwen3.8-Flash-Next-NVFP4-nvidia",
)
HAS_CKPT = os.path.isdir(CKPT)

COS_ACCEPT = 0.99999

# Real checkpoint geometry (config.json: hidden_size 2560,
# moe_intermediate_size 640).
HIDDEN = 2560
INTER = 640


def _synthetic_modelopt_proj(n: int, k: int, seed: int):
    """Random packed NVFP4 tensors with raw ModelOpt dtypes."""
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    # e4m3 block scales in a sane range (avoid the 0x7F NaN corner).
    scale_vals = (torch.rand((n, k // NVFP4_GROUP_SIZE), generator=g) * 0.2 + 0.01).to(
        torch.float8_e4m3fn
    )
    scale_2 = torch.tensor(0.0021, dtype=torch.float32)
    return packed, scale_vals, scale_2


class TestNvfp4Conventions(unittest.TestCase):
    """Format-level checks that need no checkpoint."""

    def test_a_low_nibble_is_the_even_element(self):
        # Byte 0x21: low nibble 1 -> +0.5 (element 0), high nibble 2 -> +1.0
        # (element 1). Pins the low-nibble-first convention shared by
        # PR #2176, the compressed-tensors scheme and Basalt's ggml dots.
        packed = torch.tensor([[0x21]], dtype=torch.uint8)
        vals = unpack_nvfp4_weights(packed)
        self.assertEqual(tuple(vals.shape), (1, 2))
        self.assertAlmostEqual(float(vals[0, 0]), 0.5, places=7)
        self.assertAlmostEqual(float(vals[0, 1]), 1.0, places=7)

    def test_a_sign_nibble_decodes_negative(self):
        packed = torch.tensor([[0xF8]], dtype=torch.uint8)  # -0.0 low, -6.0 high
        vals = unpack_nvfp4_weights(packed)
        self.assertEqual(float(vals[0, 0]), 0.0)
        self.assertAlmostEqual(float(vals[0, 1]), -6.0, places=7)

    def test_a_fold_matches_pr_formula(self):
        block = torch.tensor([[1.0, 2.0]], dtype=torch.float32).to(torch.float8_e4m3fn)
        glob = torch.tensor(0.5, dtype=torch.float32)
        folded = fold_nvfp4_scales(block, glob)
        self.assertEqual(folded.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(folded.to(torch.float32), block.to(torch.float32) * 0.5))

    def test_a_scale_direction_is_judged_against_reference_amax(self):
        # Direction cannot be judged from the folded tensor alone (e2m1<=6
        # and e4m3<=448 cap any product), so the guard compares the
        # dequantised amax with external ground truth: a reference that is
        # six orders of magnitude off must be refused and named.
        packed, block, glob = _synthetic_modelopt_proj(16, 64, seed=1)
        with self.assertRaises(ValueError) as ctx:
            kt_layout_from_modelopt(packed, block, glob, reference_amax=1e6)
        self.assertIn("QUANTISE", str(ctx.exception))
        # Inside the tolerance the same tensors are accepted.
        folded = fold_nvfp4_scales(block, glob).to(torch.float32)
        values = unpack_nvfp4_weights(packed).view(16, -1, 16)
        ok_amax = float((values * folded.unsqueeze(-1)).abs().max())
        lay = kt_layout_from_modelopt(packed, block, glob, reference_amax=ok_amax * 3)
        self.assertEqual(lay.packed.dtype, torch.uint8)


class TestReferenceVsOracleSynthetic(unittest.TestCase):
    """Reference GEMM == float64 oracle up to the bf16 scale folding."""

    def test_a_gemm_cosine_on_random_small_projector(self):
        packed, block, glob = _synthetic_modelopt_proj(64, 128, seed=7)
        layout = kt_layout_from_modelopt(packed, block, glob)
        x = (torch.randn(4, 128, generator=torch.Generator().manual_seed(8)) * 0.5).to(
            torch.bfloat16
        )
        y_ref = nvfp4_gemm_reference(x, layout.packed, layout.scale)
        w64 = dequant_modelopt_float64(packed, block, glob)
        y_oracle = x.to(torch.float64) @ w64.T
        self.assertGreaterEqual(cosine_similarity_flat(y_ref, y_oracle), COS_ACCEPT)

    def test_a_dequant_matches_float64_dequant(self):
        packed, block, glob = _synthetic_modelopt_proj(32, 64, seed=9)
        layout = kt_layout_from_modelopt(packed, block, glob)
        dense = dequant_from_kt_layout(layout.packed, layout.scale, torch.float64)
        oracle = dequant_modelopt_float64(packed, block, glob)
        self.assertGreaterEqual(cosine_similarity_flat(dense, oracle), COS_ACCEPT)
        # bf16 folding must be a rounding, not a systematic change: max
        # relative deviation stays inside bf16's own step (2^-8).
        rel = ((dense - oracle).abs() / oracle.abs().clamp_min(1e-9)).max()
        self.assertLessEqual(float(rel), 2.0**-8 + 1e-6)

    def test_a_fused_gate_up_is_a_row_concat(self):
        packed, block, glob = _synthetic_modelopt_proj(16, 64, seed=11)
        a = kt_layout_from_modelopt(packed, block, glob)
        b = kt_layout_from_modelopt(packed.flip(0).contiguous(), block, glob)
        fused = fuse_gate_up(a, b)
        self.assertEqual(tuple(fused.packed.shape), (32, 32))
        self.assertTrue(torch.equal(fused.packed[:16], a.packed))
        self.assertTrue(torch.equal(fused.packed[16:], b.packed))

    def test_a_expert_forward_reference_shape(self):
        g, gb, gg = _synthetic_modelopt_proj(16, 32, seed=13)
        d, db, dg = _synthetic_modelopt_proj(32, 16, seed=14)
        gate = kt_layout_from_modelopt(g, gb, gg)
        up = kt_layout_from_modelopt(g.flip(0).contiguous(), gb, gg)
        down = kt_layout_from_modelopt(d, db, dg)
        x = torch.randn(3, 32, generator=torch.Generator().manual_seed(15)).to(
            torch.bfloat16
        )
        y = expert_forward_reference(x, gate, up, down)
        self.assertEqual(tuple(y.shape), (3, 32))
        self.assertTrue(torch.isfinite(y).all())


@unittest.skipUnless(HAS_CKPT, f"NVFP4 checkpoint not present at {CKPT}")
class TestRealCheckpointAcceptance(unittest.TestCase):
    """The section 6 row 5 acceptance: layer 0, experts 0..3, real shapes."""

    @classmethod
    def setUpClass(cls):
        cls.layouts = load_layer_experts_kt_layout(CKPT, 0, [0, 1, 2, 3])
        g = torch.Generator().manual_seed(20261025)
        cls.x_gate = (torch.randn(4, HIDDEN, generator=g) * 0.4).to(torch.bfloat16)
        cls.x_down = (torch.randn(4, INTER, generator=g) * 0.4).to(torch.bfloat16)

    def _oracle(self, expert: int, proj: str) -> torch.Tensor:
        raw = load_expert_projection(CKPT, 0, expert, proj)
        return dequant_modelopt_float64(
            raw["weight"], raw["weight_scale"], raw["weight_scale_2"]
        )

    def test_a_scale_direction_matches_real_bf16_weights(self):
        # Empirical convention gate on the REAL checkpoint: the BF16
        # shared-expert projection (same model, same training, same tensor
        # shape class) is ground truth for weight magnitude. Dequantising
        # the routed NVFP4 experts with the multiply-direction
        # weight_scale_2 must land within the guard's 16x band of it; an
        # inverted scale would miss by ~1e10 and raise.
        import json as _json

        from safetensors import safe_open as _safe_open

        key = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
        with open(os.path.join(CKPT, "model.safetensors.index.json")) as f:
            shard = _json.load(f)["weight_map"][key]
        with _safe_open(os.path.join(CKPT, shard), framework="pt") as f:
            ref_amax = float(f.get_tensor(key).to(torch.float32).abs().max())
        self.assertGreater(ref_amax, 0.0)
        for expert in range(4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                raw = load_expert_projection(CKPT, 0, expert, proj)
                kt_layout_from_modelopt(
                    raw["weight"],
                    raw["weight_scale"],
                    raw["weight_scale_2"],
                    raw.get("input_scale"),
                    reference_amax=ref_amax,
                )

    def test_a_checkpoint_geometry_and_dtypes(self):
        for expert in range(4):
            lay = self.layouts[expert]
            # gate/up packed rows are 640 (intermediate); K halves: 2560/2.
            self.assertEqual(tuple(lay["gate_proj"].packed.shape), (INTER, HIDDEN // 2))
            self.assertEqual(tuple(lay["up_proj"].packed.shape), (INTER, HIDDEN // 2))
            self.assertEqual(tuple(lay["down_proj"].packed.shape), (HIDDEN, INTER // 2))
            self.assertEqual(lay["gate_proj"].packed.dtype, torch.uint8)
            self.assertEqual(tuple(lay["gate_proj"].scale.shape), (INTER, HIDDEN // NVFP4_GROUP_SIZE))
            self.assertEqual(lay["gate_proj"].scale.dtype, torch.bfloat16)
            self.assertEqual(tuple(lay["down_proj"].scale.shape), (HIDDEN, INTER // NVFP4_GROUP_SIZE))

    def test_a_fused_gate_up_gemm_2560_to_1280(self):
        for expert in range(4):
            lay = self.layouts[expert]
            w13 = fuse_gate_up(lay["gate_proj"], lay["up_proj"])
            self.assertEqual(tuple(w13.packed.shape), (2 * INTER, HIDDEN // 2))
            y_ref = nvfp4_gemm_reference(self.x_gate, w13.packed, w13.scale)
            self.assertEqual(tuple(y_ref.shape), (4, 2 * INTER))
            gate64 = self._oracle(expert, "gate_proj")
            up64 = self._oracle(expert, "up_proj")
            w13_64 = torch.cat([gate64, up64], dim=0)
            y_oracle = self.x_gate.to(torch.float64) @ w13_64.T
            cos = cosine_similarity_flat(y_ref, y_oracle)
            self.assertGreaterEqual(
                cos, COS_ACCEPT, f"expert {expert} fused gate/up cosine {cos}"
            )

    def test_a_single_gate_and_up_gemms(self):
        for expert in range(4):
            for proj in ("gate_proj", "up_proj"):
                lay = self.layouts[expert][proj]
                y_ref = nvfp4_gemm_reference(self.x_gate, lay.packed, lay.scale)
                y_oracle = self.x_gate.to(torch.float64) @ self._oracle(expert, proj).T
                cos = cosine_similarity_flat(y_ref, y_oracle)
                self.assertGreaterEqual(
                    cos, COS_ACCEPT, f"expert {expert} {proj} cosine {cos}"
                )

    def test_a_down_gemm_640_to_2560(self):
        for expert in range(4):
            lay = self.layouts[expert]["down_proj"]
            y_ref = nvfp4_gemm_reference(self.x_down, lay.packed, lay.scale)
            self.assertEqual(tuple(y_ref.shape), (4, HIDDEN))
            y_oracle = self.x_down.to(torch.float64) @ self._oracle(expert, "down_proj").T
            cos = cosine_similarity_flat(y_ref, y_oracle)
            self.assertGreaterEqual(
                cos, COS_ACCEPT, f"expert {expert} down_proj cosine {cos}"
            )

    def test_a_scale_folding_is_the_only_measured_error(self):
        # The gap to the float64 oracle must stay at bf16-rounding size, not
        # at e.g. nibble-order size (which would be O(1) and order 0.99).
        lay = self.layouts[0]["gate_proj"]
        y_ref = nvfp4_gemm_reference(self.x_gate, lay.packed, lay.scale)
        y_oracle = self.x_gate.to(torch.float64) @ self._oracle(0, "gate_proj").T
        rel = ((y_ref.to(torch.float64) - y_oracle).abs() / y_oracle.abs().clamp_min(1e-6)).median()
        self.assertLess(float(rel), 5e-3)


if __name__ == "__main__":
    unittest.main()
