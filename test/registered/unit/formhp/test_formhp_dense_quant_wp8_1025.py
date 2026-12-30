# SPDX-License-Identifier: Apache-2.0
"""WP8 acceptance: dense BF16 -> FP8 E4M3 per-channel spec + KLD gate tool.

Design spec
row 8: (a) quantiser error on a REAL BF16 tensor slice read from the
checkpoint safetensors is <= the closed bound
    |w_hat - w| <= |w| * (2**-4 + 2**-24) + scale * 2**-10
everywhere (no slack in the bound), and the tensor-level RMS error ratio
stays <= 2**-4/sqrt(3); (b) the KLD gate tool on synthetic logits
reproduces a known KLD (closed form for a single-class logit shift:
KLD = ln(1 + (e^c - 1) p_j) - p_j c) and its documented decision rule
(PASS <=> mean_kld <= --max-kld AND top1 >= --min-top1, exit 0/1, input
errors exit 2) behaves as specified.

Everything except the real-slice test runs without the checkpoint.
"""

from __future__ import annotations

import importlib.util
import io
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

from flliper.srt.formhp_dense_quant import (
    RMS_RATIO_BOUND,
    dequantize_e4m3_per_channel,
    dense_quant_policy,
    fp8_e4m3_elementwise_bound,
    per_channel_scales,
    quantize_dense_e4m3_per_channel,
    rms_error_ratio,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
KLD_TOOL_PATH = REPO_ROOT / "tools" / "formhp_kld_gate.py"

CKPT = os.environ.get(
    "FLLIPER_FORMHP_CKPT",
    "/models/Qwen3.8-Flash-Next-NVFP4-nvidia",
)
CKPT_PRESENT = (Path(CKPT) / "model.safetensors.index.json").exists()


def _load_kld_tool():
    """Import tools/formhp_kld_gate.py as a module (tools/ is not a package)."""
    spec = importlib.util.spec_from_file_location(
        "formhp_kld_gate", KLD_TOOL_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQuantiserBoundSynthetic(unittest.TestCase):
    """Elementwise bound and scheme invariants on adversarial synthetic data."""

    def _check_bound(self, w: torch.Tensor) -> None:
        codes, scales = quantize_dense_e4m3_per_channel(w)
        self.assertEqual(codes.dtype, torch.float8_e4m3fn)
        self.assertTrue(bool(torch.isfinite(scales).all()))
        self.assertTrue(bool((scales > 0).all()))
        w_hat = dequantize_e4m3_per_channel(codes, scales)
        err = (w_hat - w.to(torch.float32)).abs()
        bound = fp8_e4m3_elementwise_bound(w, scales)
        bad = int((err > bound).sum())
        self.assertEqual(
            bad, 0, f"{bad} bound violations, max excess "
            f"{float((err - bound).max()):.3e}"
        )

    def test_bound_holds_on_adversarial_grid(self):
        # binade-boundary half-ulp midpoints (worst-case rounding), mixed
        # magnitudes across the full e4m3 dynamic range (448 down to 2**-9
        # subnormals), zeros, and negative values.
        midpoints = torch.tensor(
            [1.0625, 1.1875, 2.0625, 4.0625, 8.0625, 16.0625, 64.0625,
             264.0, 0.0322265625, 0.001953125, 0.0, -1.0625, -448.0]
        )
        w = torch.stack(
            [
                midpoints.repeat(4)[:32],
                torch.linspace(-448.0, 448.0, 32),
                (torch.rand(32) * 2 - 1) * 1e-3,
                torch.where(torch.arange(32) % 2 == 0, 448.0, 448.0 * 2**-11),
            ]
        ).to(torch.bfloat16)
        self._check_bound(w)

    def test_zero_row_dequant_is_exact_zero_no_nan(self):
        w = torch.zeros(4, 16, dtype=torch.bfloat16)
        w[1] = torch.randn(16).to(torch.bfloat16)
        codes, scales = quantize_dense_e4m3_per_channel(w)
        self.assertTrue(bool((scales[0] > 0).all()))
        w_hat = dequantize_e4m3_per_channel(codes, scales)
        self.assertTrue(bool(torch.isfinite(w_hat).all()))
        self.assertTrue(bool((w_hat[0] == 0).all()))

    def test_subnormal_round_to_zero_is_covered_by_bound(self):
        # amax=1 per row; one value at amax * 2**-20 (= 448*2**-20 in e4m3
        # units, below half the minimum subnormal 2**-9) rounds to code 0.
        # The absolute error is then w itself <= scale * 2**-10.
        w = torch.zeros(2, 16, dtype=torch.bfloat16)
        w[:, 0] = 1.0
        w[:, 1] = 2.0**-20
        self._check_bound(w)
        codes, scales = quantize_dense_e4m3_per_channel(w)
        self.assertTrue(bool((codes[:, 1].to(torch.float32) == 0).all()))

    def test_scale_is_row_amax_over_448_and_amax_is_exact(self):
        w = torch.randn(8, 32).to(torch.bfloat16) * 0.02
        scales = per_channel_scales(w)
        expected = w.to(torch.float32).abs().amax(dim=1) / 448.0
        self.assertTrue(
            bool(torch.allclose(scales, expected, rtol=0, atol=0))
        )
        codes, scales = quantize_dense_e4m3_per_channel(w)
        deq = dequantize_e4m3_per_channel(codes, scales)
        amax_idx = w.to(torch.float32).abs().argmax(dim=1)
        rows = torch.arange(w.shape[0])
        # 448 is exactly representable in e4m3, so the row amax round-trips
        # up to the fp32 scale multiply (one fp32 rounding step).
        self.assertTrue(
            bool(
                torch.isclose(
                    deq[rows, amax_idx],
                    w[rows, amax_idx].to(torch.float32),
                    rtol=2.0**-22,
                    atol=0.0,
                ).all()
            )
        )

    def test_rms_ratio_within_bound_on_lognormal(self):
        gen = torch.Generator().manual_seed(1234)
        w = (torch.randn(256, 256, generator=gen) * 0.02).to(torch.bfloat16)
        codes, scales = quantize_dense_e4m3_per_channel(w)
        w_hat = dequantize_e4m3_per_channel(codes, scales)
        ratio = rms_error_ratio(w, w_hat)
        self.assertLessEqual(ratio, RMS_RATIO_BOUND)


class TestPolicyTable(unittest.TestCase):
    """Shape-rule decisions on the real checkpoint names (hardcoded shapes
    read from the checkpoint index; no checkpoint access needed)."""

    def _act(self, name, shape, dtype=torch.bfloat16):
        return dense_quant_policy(name, torch.Size(shape), dtype).action

    def test_dense_set_is_fp8(self):
        cases = [
            ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", [10240, 2560]),
            ("model.language_model.layers.0.linear_attn.in_proj_z.weight", [6144, 2560]),
            ("model.language_model.layers.0.linear_attn.out_proj.weight", [2560, 6144]),
            ("model.language_model.layers.11.self_attn.q_proj.weight", [12288, 2560]),
            ("model.language_model.layers.11.self_attn.k_proj.weight", [512, 2560]),
            ("model.language_model.layers.11.self_attn.v_proj.weight", [512, 2560]),
            ("model.language_model.layers.11.self_attn.o_proj.weight", [2560, 6144]),
            ("model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight", [640, 2560]),
            ("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", [640, 2560]),
            ("model.language_model.layers.0.mlp.shared_expert.up_proj.weight", [640, 2560]),
            ("model.language_model.layers.0.mlp.shared_expert.down_proj.weight", [2560, 640]),
            ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", [10240, 320]),
            ("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", [320, 10240]),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", [10240, 320]),
        ]
        for name, shape in cases:
            self.assertEqual(self._act(name, shape), "fp8", name)

    def test_router_and_gates_are_kept(self):
        self.assertEqual(
            self._act("model.language_model.layers.0.mlp.gate.weight", [512, 2560]),
            "keep",
        )
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.mlp.shared_expert_gate.weight", [1, 2560]
            ),
            "keep",
        )

    def test_tiny_2d_tables_are_kept(self):
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.attn_hyper_connection."
                "block_inject_weight.weight",
                [4, 10240],
            ),
            "keep",
        )
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                [48, 2560],
            ),
            "keep",
        )

    def test_non2d_and_embed_are_kept(self):
        self.assertEqual(
            self._act("model.language_model.layers.0.linear_attn.A_log", [48]), "keep"
        )
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                [10240, 1, 4],
            ),
            "keep",
        )
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.linear_attn.norm.weight", [128]
            ),
            "keep",
        )
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                [10240],
            ),
            "keep",
        )
        self.assertEqual(
            self._act(
                "model.language_model.embed_tokens.weight", [248320, 2560]
            ),
            "keep",
        )

    def test_head_and_unknown_and_dtype_rules(self):
        self.assertEqual(self._act("lm_head.weight", [248320, 2560]), "fp8_head")
        # Unknown 2-D BF16 matrix above the tiny floor: keep, do not guess.
        self.assertEqual(self._act("model.some.new.matrix.weight", [1024, 1024]), "keep")
        # Non-BF16/FP32 dtype in the dense set: keep.
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                [2560, 6144],
                dtype=torch.float16,
            ),
            "keep",
        )
        # FP32 in the dense set is quantisable.
        self.assertEqual(
            self._act(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                [2560, 6144],
                dtype=torch.float32,
            ),
            "fp8",
        )

    def test_reason_is_documented_for_router_keep(self):
        dec = dense_quant_policy(
            "model.language_model.layers.0.mlp.gate.weight",
            torch.Size([512, 2560]),
            torch.bfloat16,
        )
        self.assertEqual(dec.action, "keep")
        self.assertIn("keep-rule", dec.reason)


@unittest.skipUnless(CKPT_PRESENT, f"checkpoint not present at {CKPT}")
class TestRealCheckpointSlice(unittest.TestCase):
    """Spec section 6 row 8: quantiser error on a REAL BF16 tensor slice
    read from safetensors <= the closed bound."""

    def test_real_slice_bound_and_rms(self):
        import json

        from safetensors import safe_open

        name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        index = json.loads(
            (Path(CKPT) / "model.safetensors.index.json").read_text()
        )
        shard = index["weight_map"][name]
        with safe_open(str(Path(CKPT) / shard), framework="pt") as f:
            w = f.get_tensor(name)
        self.assertEqual(w.dtype, torch.bfloat16)
        self.assertEqual(tuple(w.shape), (10240, 2560))
        dec = dense_quant_policy(name, w.shape, w.dtype)
        self.assertEqual(dec.action, "fp8")
        codes, scales = quantize_dense_e4m3_per_channel(w)
        self.assertEqual(codes.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(scales.shape), (10240,))
        w_hat = dequantize_e4m3_per_channel(codes, scales)
        err = (w_hat - w.to(torch.float32)).abs()
        bound = fp8_e4m3_elementwise_bound(w, scales)
        self.assertEqual(int((err > bound).sum()), 0)
        ratio = rms_error_ratio(w, w_hat)
        self.assertLessEqual(ratio, RMS_RATIO_BOUND)


class TestKldGateTool(unittest.TestCase):
    """tools/formhp_kld_gate.py: known-KLD reproduction and decision rule."""

    @classmethod
    def setUpClass(cls):
        cls.tool = _load_kld_tool()

    def _dumps(self, tmpdir, ref, cand):
        r = os.path.join(tmpdir, "ref.npy")
        c = os.path.join(tmpdir, "cand.npy")
        np.save(r, ref.astype(np.float32))
        np.save(c, cand.astype(np.float32))
        return r, c

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = self.tool.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_known_kld_closed_form(self):
        # Single-class logit shift by c: with p = softmax(ref),
        # KLD(P||Q) = ln(1 + (e^c - 1) p_j) - p_j c, row-wise identical.
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(16, 64))
        for c in (0.5, -0.3):
            cand = ref.copy()
            cand[:, 7] += c
            res = self.tool.evaluate(ref, cand, max_kld=1e9, min_top1=0.0)
            p = self.tool.softmax_f64(ref)
            closed = np.log1p((np.exp(c) - 1) * p[:, 7]) - p[:, 7] * c
            self.assertAlmostEqual(res["mean_kld"], float(closed.mean()), delta=1e-12)
            self.assertAlmostEqual(float(res["max_kld"]), float(closed.max()), delta=1e-12)

    def test_identical_dumps_pass(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(size=(8, 32))
        with tempfile.TemporaryDirectory() as tmp:
            r, c = self._dumps(tmp, ref, ref.copy())
            code, out, _ = self._run([r, c])
        self.assertEqual(code, 0)
        self.assertIn("verdict=PASS", out)
        self.assertIn("mean=0", out)
        self.assertIn("top1=1.0000", out)

    def test_machine_line_format(self):
        rng = np.random.default_rng(2)
        ref = rng.normal(size=(5, 16))
        with tempfile.TemporaryDirectory() as tmp:
            r, c = self._dumps(tmp, ref, ref + rng.normal(scale=1e-4, size=ref.shape))
            code, out, _ = self._run([r, c])
        m = re.search(
            r"FORMHP-KLD n=(\d+) mean=(\S+) median=(\S+) p90=(\S+) "
            r"max=(\S+) top1=(\S+) verdict=(PASS|FAIL)",
            out,
        )
        self.assertIsNotNone(m, out)
        self.assertEqual(m.group(1), "5")
        self.assertEqual(code, 0)

    def test_kld_threshold_flips_verdict(self):
        rng = np.random.default_rng(3)
        ref = rng.normal(size=(16, 64))
        cand = ref.copy()
        cand[:, 7] += 0.5
        with tempfile.TemporaryDirectory() as tmp:
            r, c = self._dumps(tmp, ref, cand)
            code_lo, out_lo, _ = self._run([r, c, "--max-kld", "1e-9"])
            code_hi, out_hi, _ = self._run([r, c, "--max-kld", "0.05"])
        self.assertEqual(code_lo, 1)
        self.assertIn("verdict=FAIL", out_lo)
        self.assertEqual(code_hi, 0)
        self.assertIn("verdict=PASS", out_hi)

    def test_top1_gate_fails_independently_of_kld(self):
        # One row of ten has its top-1 token flipped by a perturbation so
        # small the KLD gate stays far below threshold: the top1 rule alone
        # must fail the run (documented AND in the decision rule).
        rng = np.random.default_rng(4)
        ref = rng.normal(size=(10, 48))
        cand = ref.copy()
        row = ref[0]
        second = np.argsort(row)[-2]
        best = np.argsort(row)[-1]
        cand[0, second] = row[best] + 1e-6
        with tempfile.TemporaryDirectory() as tmp:
            r, c = self._dumps(tmp, ref, cand)
            code, out, _ = self._run([r, c])
        self.assertEqual(code, 1)
        self.assertIn("verdict=FAIL", out)
        self.assertIn("top1=0.9000", out)

    def test_pt_dict_format_is_accepted(self):
        rng = np.random.default_rng(5)
        ref = torch.from_numpy(rng.normal(size=(4, 20)).astype(np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            r = os.path.join(tmp, "ref.pt")
            c = os.path.join(tmp, "cand.pt")
            torch.save({"logits": ref}, r)
            torch.save({"logits": ref.clone()}, c)
            code, out, _ = self._run([r, c])
        self.assertEqual(code, 0)
        self.assertIn("verdict=PASS", out)

    def test_input_errors_exit_2(self):
        rng = np.random.default_rng(6)
        ref = rng.normal(size=(4, 20))
        with tempfile.TemporaryDirectory() as tmp:
            r = os.path.join(tmp, "ref.npy")
            bad = os.path.join(tmp, "bad.npy")
            np.save(r, ref.astype(np.float32))
            np.save(bad, rng.normal(size=(5, 20)).astype(np.float32))
            code, _, err = self._run([r, bad])
            self.assertEqual(code, 2)
            self.assertIn("FORMHP-KLD-ERROR", err)
            weird = os.path.join(tmp, "bad.txt")
            Path(weird).write_text("not a dump")
            code, _, err = self._run([r, weird])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
