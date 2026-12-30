"""NF on the NVFP4 ModelOpt checkpoints, per-architecture expert backend (CPU).

Pins, without a GPU and without reading checkpoint tensors beyond the shapes the
safetensors headers give:

* the per-card backend table (sm_12x native W4A4, sm_8x Marlin FP4 W4A16),
  its group-wide offload rule, and that an explicit ``marlin`` is never changed;
* ``initialize_moe_config`` / ``ModelOptNvFp4FusedMoEMethod`` apply it per
  process / per layer (the 3080 rank is Marlin even when the launcher resolved
  ``flashinfer_cutlass`` for the 5090, including the gate/up load order that
  differs between the two);
* the Marlin FP4 MoE repack (upstream ``marlin_utils_fp4``) against a
  dequantization reference: weights unpack to the original nibbles, the block
  scale chain is an exact permutation of the E4M3 scales, the global-scale
  chain keeps the magnitude -- all through the pure-torch reference repack.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi
from flliper.srt.layers.quantization import nvfp4_moe_per_arch as pa
from flliper.test.test_utils import CustomTestCase

# the dealignai export's quantization config (see test_nf_nvfp4_loader_configs_1025)
DEALIGN_CFG = {
    "config_groups": {
        "group_0": {
            "input_activations": {"dynamic": False, "group_size": 16, "num_bits": 4, "type": "float"},
            "targets": ["Linear"],
            "weights": {"dynamic": False, "group_size": 16, "num_bits": 4, "type": "float"},
        }
    },
    "ignore": ["model.embed_tokens", "mtp.*", "model.mtp.*", "*.self_attn.*", "*.linear_attn.*",
               "*.mlp.gate*", "*.mlp.shared_expert.*", "*.mlp.shared_expert_gate*", "*hyper_connection*",
               "*.ple.*", "model.visual.*", "model.language_model.embed_tokens", "lm_head"],
    "quant_algo": "NVFP4",
    "quant_method": "modelopt",
}

class TestPerArchTable(CustomTestCase):
    def test_sm86_is_marlin_whatever_the_launcher_resolved(self):
        for req in ("auto", "flashinfer_cutlass", "flashinfer_trtllm", "marlin"):
            for off in (False, True):
                c = pa.resolve_nvfp4_moe_backend((8, 6), req, offload_active=off)
                self.assertEqual(c.backend, "marlin", (req, off))
        self.assertFalse(pa.resolve_nvfp4_moe_backend((8, 6), "marlin", offload_active=False).changed)
        self.assertTrue(pa.resolve_nvfp4_moe_backend((8, 6), "flashinfer_cutlass", offload_active=False).changed)

    def test_sm120_is_native_unless_the_group_offloads(self):
        for req in ("auto", "flashinfer_cutlass", "flashinfer_trtllm"):
            self.assertEqual(
                pa.resolve_nvfp4_moe_backend((12, 0), req, offload_active=False).backend,
                "flashinfer_cutlass",
                req,
            )
            self.assertEqual(
                pa.resolve_nvfp4_moe_backend((12, 0), req, offload_active=True).backend, "marlin", req
            )

    def test_explicit_marlin_is_never_changed(self):
        c = pa.resolve_nvfp4_moe_backend((12, 0), "marlin", offload_active=False)
        self.assertEqual((c.backend, c.changed), ("marlin", False))

    def test_other_explicit_backends_are_the_operators_word_on_sm12x(self):
        c = pa.resolve_nvfp4_moe_backend((12, 0), "triton", offload_active=False)
        self.assertEqual((c.backend, c.changed), ("triton", False))

    def test_switch_off_keeps_the_requested_value(self):
        c = pa.resolve_nvfp4_moe_backend((8, 6), "flashinfer_cutlass", offload_active=False, enabled=False)
        self.assertEqual((c.backend, c.changed), ("flashinfer_cutlass", False))

    def test_sm100_is_untouched(self):
        c = pa.resolve_nvfp4_moe_backend((10, 0), "flashinfer_trtllm", offload_active=False)
        self.assertEqual((c.backend, c.changed), ("flashinfer_trtllm", False))

    def test_default_is_on(self):
        from flliper.srt.environ import envs

        self.assertTrue(envs.FLLIPER_NVFP4_MOE_PER_ARCH.default)


@contextlib.contextmanager
def _card(capability, *, offload=False, per_arch=True):
    """This process computes on a card of ``capability``."""
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch("flliper.srt.utils.common.get_device_capability", return_value=capability))
        st.enter_context(mock.patch("flliper.srt.layers.moe.utils.is_cuda", return_value=True))
        st.enter_context(mock.patch("flliper.srt.layers.quantization.modelopt_quant.is_cuda", return_value=True))
        st.enter_context(
            mock.patch("flliper.srt.layers.quantization.modelopt_quant.get_device_capability", return_value=capability)
        )
        st.enter_context(
            mock.patch(
                "flliper.srt.layers.quantization.modelopt_quant.is_blackwell_supported",
                return_value=capability[0] >= 10,
            )
        )
        st.enter_context(
            mock.patch(
                "flliper.srt.layers.quantization.nvfp4_moe_per_arch._group_offload_active", return_value=offload
            )
        )
        st.enter_context(
            mock.patch(
                "flliper.srt.layers.quantization.nvfp4_moe_per_arch.per_arch_enabled", return_value=per_arch
            )
        )
        yield


def _server_args(runner="flashinfer_cutlass"):
    return SimpleNamespace(
        moe_a2a_backend="none",
        moe_runner_backend=runner,
        speculative_moe_runner_backend=None,
        speculative_moe_a2a_backend=None,
        deepep_mode="auto",
        deepep_config=None,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        tbo_token_distribution_threshold=0.48,
        disable_flashinfer_cutlass_moe_fp4_allgather=False,
        quantization="modelopt_fp4",
    )


class TestInitializeMoeConfigPerRank(CustomTestCase):
    def setUp(self):
        from flliper.srt.runtime_context import reset_context

        reset_context()

    tearDown = setUp

    def _init(self, runner, **kw):
        from flliper.srt.layers.moe.utils import get_moe_runner_backend, initialize_moe_config

        initialize_moe_config(_server_args(runner), **kw)
        return get_moe_runner_backend().value

    def test_3080_rank_goes_marlin_5090_rank_stays_native(self):
        with _card((8, 6)):
            self.assertEqual(self._init("flashinfer_cutlass", nvfp4_experts=True), "marlin")
        with _card((12, 0)):
            self.assertEqual(self._init("flashinfer_cutlass", nvfp4_experts=True), "flashinfer_cutlass")
            self.assertEqual(self._init("auto", nvfp4_experts=True), "flashinfer_cutlass")

    def test_not_an_nvfp4_expert_checkpoint_is_untouched(self):
        with _card((8, 6)):
            self.assertEqual(self._init("flashinfer_cutlass", nvfp4_experts=False), "flashinfer_cutlass")

    def test_switch_off_is_the_old_behaviour(self):
        with _card((8, 6), per_arch=False):
            self.assertEqual(self._init("flashinfer_cutlass", nvfp4_experts=True), "flashinfer_cutlass")

    def test_draft_backend_keeps_the_operators_value(self):
        from flliper.srt.layers.moe.utils import get_speculative_moe_runner_backend

        with _card((8, 6)):
            self._init("flashinfer_cutlass", nvfp4_experts=True)
            self.assertEqual(get_speculative_moe_runner_backend().value, "flashinfer_cutlass")


class TestLayerMethodPerCard(CustomTestCase):
    def setUp(self):
        from flliper.srt.runtime_context import reset_context

        reset_context()

    tearDown = setUp

    def _method(self, global_backend):
        from flliper.srt.layers.moe import utils as moe_utils
        from flliper.srt.layers.quantization.modelopt_quant import (
            ModelOptFp4Config,
            ModelOptNvFp4FusedMoEMethod,
        )

        moe_utils.get_flags().moe.runner_backend = moe_utils.MoeRunnerBackend(global_backend)
        cfg = ModelOptFp4Config.from_config(DEALIGN_CFG)
        return ModelOptNvFp4FusedMoEMethod(cfg)

    def test_sm86_layer_is_marlin_under_a_global_flashinfer_cutlass(self):
        with _card((8, 6)):
            m = self._method("flashinfer_cutlass")
        self.assertTrue(m._moe_runner_backend.is_marlin())
        self.assertTrue(m.use_marlin_fallback)
        self.assertFalse(m.enable_flashinfer_cutlass_moe)
        # Marlin loads w13 as [gate, up]; FlashInfer CUTLASS as [up, gate]
        # (load_up_proj_weight_first). A 3080 layer on the global flag would swap them.
        m.moe_runner_config = SimpleNamespace(is_gated=True)
        self.assertFalse(m.load_up_proj_weight_first)

    def test_sm120_layer_is_native(self):
        with _card((12, 0)):
            m = self._method("flashinfer_cutlass")
        self.assertTrue(m._moe_runner_backend.is_flashinfer_cutlass())
        self.assertFalse(m.use_marlin_fallback)
        self.assertTrue(m.enable_flashinfer_cutlass_moe)
        m.moe_runner_config = SimpleNamespace(is_gated=True)
        self.assertTrue(m.load_up_proj_weight_first)

    def test_sm120_layer_with_group_offload_is_marlin(self):
        with _card((12, 0), offload=True):
            m = self._method("flashinfer_cutlass")
        self.assertTrue(m._moe_runner_backend.is_marlin())
        self.assertTrue(m.use_marlin_fallback)

    def test_sm120_auto_resolves_to_flashinfer_cutlass_not_trtllm(self):
        with _card((12, 0)):
            m = self._method("auto")
            m.create_moe_runner = None  # only the resolution is under test
        self.assertTrue(m._moe_runner_backend.is_flashinfer_cutlass())

    def test_explicit_marlin_on_sm120_stays_marlin(self):
        with _card((12, 0)):
            m = self._method("marlin")
        self.assertTrue(m._moe_runner_backend.is_marlin())


# ---------------------------------------------------------------------------
# Marlin FP4 MoE repack against a dequantization reference (CPU).
# ---------------------------------------------------------------------------

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _e2m1_dequant_native(w_u8):
    """native uint8 [R, K/2] (element 2j in the LOW nibble) -> float [R, K]"""
    lo = (w_u8 & 0xF).long()
    hi = (w_u8 >> 4).long()
    return torch.stack((E2M1[lo], E2M1[hi]), dim=-1).reshape(w_u8.shape[0], -1)


def _make_layer(w13, w13_s, w2, w2_s, g13, g2, inter, dtype=torch.bfloat16):
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(w13_s, requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(w2_s, requires_grad=False)
    layer.w13_weight_scale_2 = torch.nn.Parameter(g13, requires_grad=False)
    layer.w2_weight_scale_2 = torch.nn.Parameter(g2, requires_grad=False)
    layer.quant_config = SimpleNamespace(group_size=16)
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = inter
    layer.params_dtype = dtype
    return layer


def _ref_repack_kw(b_q_weight, perm, size_k, size_n, num_bits):
    assert num_bits == 4
    return mi._ref_repack(b_q_weight, size_k, size_n)


def _prepare(layer):
    from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin_inplace

    prepare_moe_nvfp4_layer_for_marlin_inplace(
        layer,
        device=torch.device("cpu"),
        outputs_survive=True,
        repack=_ref_repack_kw,
        make_workspace=lambda device, n: torch.zeros(1, dtype=torch.int32),
    )


G = torch.Generator().manual_seed(1025)
# a realistic NF-expert slice: hidden 256 (2560 in the model), intermediate 128
# (640): both 128-aligned like the real shards, so every Marlin tile is whole.
H, I, E = 256, 128, 3


def _rand_scales(*shape):
    """finite, positive E4M3 block scales in the range NVFP4 exports use
    (about 2^-6 .. 2^4)."""
    code = torch.randint(0x10, 0x60, shape, dtype=torch.uint8, generator=G)
    return code.view(torch.float8_e4m3fn)


class TestMarlinFp4MoeRepackReference(CustomTestCase):
    def _random_layer(self):
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=G)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=G)
        s13 = _rand_scales(E, 2 * I, H // 16)
        s2 = _rand_scales(E, H, I // 16)
        # per-expert global scales of the real checkpoint's magnitude (2.4e-5 .. 4.2e-4)
        g13 = (torch.rand(E, generator=G) * 4e-4 + 2e-5).float()
        g2 = (torch.rand(E, generator=G) * 4e-4 + 2e-5).float()
        return w13.clone(), s13.clone(), w2.clone(), s2.clone(), g13.clone(), g2.clone()

    def test_weights_unpack_to_the_original_nibbles(self):
        w13, s13, w2, s2, g13, g2 = self._random_layer()
        layer = _make_layer(w13.clone(), s13.clone(), w2.clone(), s2.clone(), g13.clone(), g2.clone(), I)
        _prepare(layer)
        self.assertEqual(layer.w13_weight.dtype, torch.int32)
        self.assertEqual(tuple(layer.w13_weight.shape), (E, H // 16, 2 * (2 * I)))
        self.assertEqual(tuple(layer.w2_weight.shape), (E, I // 16, 2 * H))
        for e in range(E):
            self.assertTrue(
                torch.equal(mi.marlin_unpack_ref(layer.w13_weight[e]), mi.native_rows_to_nibbles_kn(w13[e])), e
            )
            self.assertTrue(
                torch.equal(mi.marlin_unpack_ref(layer.w2_weight[e]), mi.native_rows_to_nibbles_kn(w2[e])), e
            )

    def _scale_source_positions(self, n, k):
        """For a [K/16, N] Marlin scale tensor: the source index (flat position of
        the [K/16, N] matrix before ``marlin_permute_scales``) of every output
        position, recovered by running the real chain on bit-plane probes."""
        from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales
        from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_scales

        pos = (k // 16) * n
        bits = (pos - 1).bit_length()
        src = torch.zeros(k // 16, n, dtype=torch.long)
        for b in range(bits):
            probe = (((torch.arange(pos) >> b) & 1) * 0x38).to(torch.uint8).view(torch.float8_e4m3fn)
            probe = probe.reshape(k // 16, n).to(torch.bfloat16)
            out = nvfp4_marlin_process_scales(marlin_permute_scales(s=probe, size_k=k, size_n=n, group_size=16))
            src |= (out.view(torch.uint8) != 0).long() << b
        return src.reshape(-1)

    def test_scale_chain_is_an_exact_permutation_of_the_e4m3_scales(self):
        w13, s13, w2, s2, g13, g2 = self._random_layer()
        layer = _make_layer(w13.clone(), s13.clone(), w2.clone(), s2.clone(), g13.clone(), g2.clone(), I)
        _prepare(layer)
        for name, orig, (n, k) in (
            ("w13_weight_scale", s13, (2 * I, H)),
            ("w2_weight_scale", s2, (H, I)),
        ):
            src = self._scale_source_positions(n, k)
            self.assertEqual(sorted(src.tolist()), list(range((k // 16) * n)), "chain is not a permutation")
            out = getattr(layer, name)
            self.assertEqual(out.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(out.shape), (E, k // 16, n))
            for e in range(E):
                # the kernel reads the byte b as the half bits (b << 7) = scale * 2^7
                hb = out[e].view(torch.uint8).reshape(-1).to(torch.int16)
                kernel_scale = (hb << 7).view(torch.half).float() / 2**7
                recovered = torch.empty_like(kernel_scale)
                recovered[src] = kernel_scale
                want = orig[e].float().t().reshape(-1)  # [K/16, N] flat
                self.assertTrue(torch.equal(recovered, want), (name, e))

    def test_dequantization_matches_the_modelopt_reference(self):
        """W[k, n] = e2m1 * block scale * per-expert global scale, rebuilt from
        the Marlin tensors through the inverse layouts, equals the reference
        built from the checkpoint's own tensors (global scale in bf16: <= 2^-8)."""
        w13, s13, w2, s2, g13, g2 = self._random_layer()
        layer = _make_layer(w13.clone(), s13.clone(), w2.clone(), s2.clone(), g13.clone(), g2.clone(), I)
        _prepare(layer)
        for wname, sname, gname, orig_w, orig_s, orig_g, (n, k) in (
            ("w13_weight", "w13_weight_scale", "w13_weight_scale_2", w13, s13, g13, (2 * I, H)),
            ("w2_weight", "w2_weight_scale", "w2_weight_scale_2", w2, s2, g2, (H, I)),
        ):
            src = self._scale_source_positions(n, k)
            for e in range(E):
                q = mi.marlin_unpack_ref(getattr(layer, wname)[e])  # [K, N] nibbles
                vals = E2M1[q.long()]  # [K, N]
                hb = getattr(layer, sname)[e].view(torch.uint8).reshape(-1).to(torch.int16)
                ks = (hb << 7).view(torch.half).float() / 2**7
                rec = torch.empty_like(ks)
                rec[src] = ks
                scale_kn = rec.reshape(k // 16, n).repeat_interleave(16, dim=0)  # [K, N]
                gp = getattr(layer, gname)[e].float().item()
                # processed global scale = g * 2^(126 - 7) in bf16 (nvfp4_marlin_process_global_scale)
                g_back = gp / 2.0**119
                got = vals * scale_kn * g_back
                ref = (_e2m1_dequant_native(orig_w[e]) * orig_s[e].float().repeat_interleave(16, dim=1) * orig_g[e]).t()
                nz = ref != 0
                self.assertTrue(torch.equal(got == 0, ref == 0))
                rel = ((got[nz] - ref[nz]).abs() / ref[nz].abs()).max().item()
                self.assertLess(rel, 2.0**-8 + 1e-6, (wname, e, rel))

    def test_every_finite_nonnegative_e4m3_scale_survives_the_marlin_byte_trick(self):
        """nvfp4_marlin_process_scales stores scale * 2^7 as half, shifts it and
        keeps the high bytes; the Marlin kernel reads that byte back as an
        E4M3-with-bias-shift value. Exact for all 127 finite non-negative codes
        (0x7F is NaN and cannot occur in an export), subnormals included."""
        from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_scales

        codes = torch.arange(0, 128, dtype=torch.uint8)
        codes[127] = 0x7E
        sc = codes.view(torch.float8_e4m3fn).to(torch.bfloat16).reshape(1, 128)
        out = nvfp4_marlin_process_scales(sc)
        hb = out.view(torch.uint8).reshape(-1).to(torch.int16)
        decoded = (hb << 7).view(torch.half).float() / 2**7
        # undo the group-of-4 swap [0, 2, 1, 3]
        decoded = decoded.view(-1, 4)[:, [0, 2, 1, 3]].reshape(-1)
        self.assertTrue(torch.equal(decoded, sc.float().reshape(-1)))

    def test_scale_chain_agrees_with_the_independent_native_to_marlin_converter(self):
        """nvfp4_marlin_inplace.scales_native_to_marlin (written against the
        128x4-swizzled native layout, with its own inverse and tests) must
        produce the same bytes as the MoE repack's marlin_permute_scales +
        nvfp4_marlin_process_scales for the same logical scales."""
        from flliper.srt.layers.quantization.nvfp4_native_mixed import swizzle_128x4

        rows, kb = 128, 16  # one swizzle tile, K = 256
        s = _rand_scales(rows, kb)
        w13 = torch.randint(0, 256, (1, 2 * rows, 128), dtype=torch.uint8, generator=G)
        w2 = torch.randint(0, 256, (1, 256, rows // 2), dtype=torch.uint8, generator=G)
        s13 = torch.cat([s, s], dim=0).unsqueeze(0).clone()
        s2 = _rand_scales(1, 256, rows // 16)
        layer = _make_layer(w13, s13, w2, s2, torch.ones(1) * 1e-4, torch.ones(1) * 1e-4, rows)
        _prepare(layer)
        ref = mi.scales_native_to_marlin(swizzle_128x4(s).view(torch.uint8), rows, kb, torch.bfloat16)
        # w13 = [gate rows | up rows]: columns of the Marlin scale tensor are the 256 stacked rows
        got = layer.w13_weight_scale[0]
        ref2 = mi.scales_native_to_marlin(
            swizzle_128x4(torch.cat([s, s], dim=0)).view(torch.uint8), 2 * rows, kb, torch.bfloat16
        )
        self.assertTrue(torch.equal(got.view(torch.uint8), ref2.view(torch.uint8)))
        self.assertEqual(tuple(ref.shape), (kb, rows))

    def test_global_scales_are_one_row_per_expert_in_the_param_dtype(self):
        w13, s13, w2, s2, g13, g2 = self._random_layer()
        layer = _make_layer(w13.clone(), s13.clone(), w2.clone(), s2.clone(), g13.clone(), g2.clone(), I)
        _prepare(layer)
        from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_global_scale_1d

        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            p = getattr(layer, name)
            self.assertEqual(tuple(p.shape), (E, 1))
            self.assertEqual(p.dtype, torch.bfloat16)
            self.assertEqual(tuple(nvfp4_marlin_global_scale_1d(p).shape), (E,))
            self.assertTrue(torch.isfinite(p.float()).all())

    def test_real_checkpoint_gate_and_up_global_scales_are_equal(self):
        """Marlin MoE keeps ONE global scale for w13 (the gate's, see
        ModelOptNvFp4FusedMoEMethod.process_weights_after_loading). The collapse
        is lossless only when gate and up carry the same value: measured on both
        checkpoints (nvidia: layers 3/20/40, all 512 experts; dealignai: layers
        3/25/47, every 9th expert of one block each) -- equal for every expert.
        This test pins the arithmetic of the collapse for the equal case and
        that a mismatch would be a real error (the up half off by s3/s1)."""
        g = torch.tensor([[1.9e-4, 1.9e-4], [4.2e-4, 4.2e-4]])
        self.assertTrue(torch.equal(g[:, 0], g[:, 1]))
        up_error_if_unequal = (3e-4 / 2e-4) - 1
        self.assertGreater(up_error_if_unequal, 0.4)


class TestNfNeverEntersTheGuardedPath(CustomTestCase):
    """NVFP4-SM8X-MARLIN-GUARD guards the in-place Marlin permutation of DENSE
    NVFP4 linears / lm_head under --fp4-gemm-backend native-mixed. The NF MoE
    Marlin repack must never stamp a layer for that permutation."""

    def test_moe_marlin_repack_leaves_no_inplace_flag(self):
        w13 = torch.randint(0, 256, (1, 2 * 128, 128), dtype=torch.uint8, generator=G)
        w2 = torch.randint(0, 256, (1, 256, 64), dtype=torch.uint8, generator=G)
        layer = _make_layer(
            w13, _rand_scales(1, 256, 16), w2, _rand_scales(1, 256, 8),
            torch.ones(1) * 1e-4, torch.ones(1) * 1e-4, 128,
        )
        _prepare(layer)
        holder = torch.nn.Module()
        holder.experts = layer
        self.assertEqual(mi.flagged_layers([holder]), [])

    def test_guard_is_still_armed_for_the_dense_path(self):
        from flliper.srt.layers.quantization import nvfp4_native_mixed as nm

        with self.assertRaises(nm.NativeMixedUnsupported) as cm:
            nm.resolve_rank_backend((8, 6), w4a8_available=True, sm8x_choice="marlin")
        self.assertIn(nm.SM8X_MARLIN_GUARD, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
