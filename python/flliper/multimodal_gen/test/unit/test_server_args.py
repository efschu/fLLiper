import os
import sys
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from flliper.multimodal_gen.configs.models.fsdp import (
    is_module_list_entry,
    is_module_list_entry_in,
    is_zimage_layer,
)
from flliper.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from flliper.multimodal_gen.registry import _get_config_info
from flliper.multimodal_gen.runtime.server_args import ServerArgs
from flliper.multimodal_gen.utils import FlexibleArgumentParser


@contextmanager
def _mock_cuda_platform(
    *,
    memory_gb: int = 80,
    available_memory_gb: int | dict[int, int] | None = None,
):
    def get_available_gpu_memory(device_id=0, **_kwargs):
        if isinstance(available_memory_gb, dict):
            return available_memory_gb[device_id]
        if available_memory_gb is not None:
            return available_memory_gb
        return memory_gb

    with (
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.is_cpu",
            return_value=False,
        ),
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.is_mps",
            return_value=False,
        ),
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.is_cuda",
            return_value=True,
        ),
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.get_device_total_memory",
            return_value=memory_gb * 1024**3,
        ),
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory",
            side_effect=get_available_gpu_memory,
        ),
        patch(
            "flliper.multimodal_gen.runtime.platforms.current_platform.enable_dit_layerwise_offload_for_wan_by_default",
            return_value=True,
        ),
    ):
        yield


class TestWarmupModeNormalization(unittest.TestCase):
    """`_adjust_warmup` resolves the canonical warmup_mode and its derived booleans."""

    def _resolve(
        self,
        *,
        warmup_mode=None,
        warmup=False,
        server_warmup=False,
        warmup_resolutions=None,
        enable_torch_compile=False,
        disagg_role=None,
        explicit=(),
    ):
        from flliper.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = ServerArgs.__new__(ServerArgs)
        sa.warmup_mode = warmup_mode
        sa.warmup = warmup
        sa.server_warmup = server_warmup
        sa.warmup_resolutions = warmup_resolutions
        sa.enable_torch_compile = enable_torch_compile
        sa.disagg_role = RoleType.MONOLITHIC if disagg_role is None else disagg_role
        sa._explicit_arg_names = set(explicit)
        sa._adjust_warmup()
        return sa

    def test_explicit_mode_off_disables_all(self):
        sa = self._resolve(warmup_mode="off", explicit=("warmup_mode",))
        self.assertEqual(sa.warmup_mode, "off")
        self.assertFalse(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_explicit_mode_request(self):
        sa = self._resolve(warmup_mode="request", explicit=("warmup_mode",))
        self.assertEqual(sa.warmup_mode, "request")
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_explicit_mode_server(self):
        sa = self._resolve(warmup_mode="server", explicit=("warmup_mode",))
        self.assertEqual(sa.warmup_mode, "server")
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)

    def test_explicit_mode_overrides_explicit_legacy(self):
        sa = self._resolve(
            warmup_mode="request",
            warmup=True,
            server_warmup=True,
            explicit=("warmup_mode", "warmup", "server_warmup"),
        )
        self.assertEqual(sa.warmup_mode, "request")
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_explicit_legacy_false_beats_defaulted_mode(self):
        # serve defaults warmup_mode="server" (not explicit); `--warmup false` wins.
        sa = self._resolve(
            warmup_mode="server",
            warmup=False,
            server_warmup=False,
            explicit=("warmup",),
        )
        self.assertEqual(sa.warmup_mode, "off")
        self.assertFalse(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_defaulted_mode_applies_without_legacy_flags(self):
        # bare `flliper serve`: warmup_mode="server" defaulted, no legacy override.
        sa = self._resolve(warmup_mode="server")
        self.assertEqual(sa.warmup_mode, "server")
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)

    def test_legacy_only_maps_to_request(self):
        sa = self._resolve(warmup_mode=None, warmup=True, explicit=("warmup",))
        self.assertEqual(sa.warmup_mode, "request")
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_resolutions_force_warmup_on(self):
        sa = self._resolve(
            warmup_mode="off",
            warmup_resolutions=["512x512"],
            explicit=("warmup_mode",),
        )
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)
        self.assertEqual(sa.warmup_mode, "request")

    def test_torch_compile_defaults_to_server_warmup(self):
        sa = self._resolve(enable_torch_compile=True)

        self.assertEqual(sa.warmup_mode, "server")
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)

    def test_legacy_warmup_on_uses_defaulted_server_mode(self):
        # `serve --warmup` (legacy ON, mode defaulted to "server" but not
        # explicit) must resolve to server-based warmup, not silently downgrade
        # to request mode.
        sa = self._resolve(warmup_mode="server", warmup=True, explicit=("warmup",))

        self.assertEqual(sa.warmup_mode, "server")
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)

    def test_torch_compile_respects_explicit_warmup_off(self):
        sa = self._resolve(
            warmup_mode="off",
            enable_torch_compile=True,
            explicit=("warmup_mode",),
        )
        self.assertEqual(sa.warmup_mode, "off")
        self.assertFalse(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_torch_compile_uses_server_warmup_for_explicit_resolutions(self):
        sa = self._resolve(
            warmup_resolutions=["1024x1024"],
            enable_torch_compile=True,
            explicit=("warmup_resolutions",),
        )
        self.assertEqual(sa.warmup_mode, "server")
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)

    def test_legacy_warmup_with_resolutions_runs_server_warmup(self):
        # Dead-zone regression: `serve --warmup --warmup-resolutions X` must run
        # server-based (synthetic) warmup, not end up with no warmup at all
        # (request-based warmup bails out when warmup_resolutions is set).
        sa = self._resolve(
            warmup_mode="server",
            warmup=True,
            warmup_resolutions=["1024x1024"],
            explicit=("warmup",),
        )
        self.assertTrue(sa.warmup)
        self.assertTrue(sa.server_warmup)
        self.assertEqual(sa.warmup_mode, "server")

    def test_disagg_role_disables_server_warmup(self):
        from flliper.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = self._resolve(
            warmup_mode="server",
            disagg_role=RoleType.DENOISER,
            explicit=("warmup_mode",),
        )
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)
        self.assertEqual(sa.warmup_mode, "request")

    def test_torch_compile_server_warmup_disabled_for_disagg_role(self):
        from flliper.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = self._resolve(enable_torch_compile=True, disagg_role=RoleType.DENOISER)
        self.assertEqual(sa.warmup_mode, "request")
        self.assertTrue(sa.warmup)
        self.assertFalse(sa.server_warmup)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            self._resolve(warmup_mode="bogus", explicit=("warmup_mode",))


class TestWarmupImageIsModelValid(unittest.TestCase):
    """The server-warmup placeholder image must be large enough for real pipelines."""

    def test_minimum_warmup_image_is_at_least_64px(self):
        import base64
        import struct

        from flliper.multimodal_gen.runtime.server_warmup import (
            MINIMUM_PICTURE_BASE64_FOR_WARMUP,
        )

        payload = MINIMUM_PICTURE_BASE64_FOR_WARMUP.split(",", 1)[-1]
        raw = base64.b64decode(payload)
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        # IHDR width/height are the two big-endian uint32 after the chunk header.
        width, height = struct.unpack(">II", raw[16:24])
        self.assertGreaterEqual(width, 64)
        self.assertGreaterEqual(height, 64)


class TestOffloadDefaults(unittest.TestCase):
    def _from_dict_with_pipeline_config(
        self,
        pipeline_config,
        *,
        memory_gb=80,
        available_memory_gb=None,
        kwargs=None,
    ):
        def get_available_gpu_memory(device_id=0, **_kwargs):
            if isinstance(available_memory_gb, dict):
                return available_memory_gb[device_id]
            if available_memory_gb is not None:
                return available_memory_gb
            return memory_gb

        with (
            patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.is_cpu",
                return_value=False,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.is_mps",
                return_value=False,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.is_cuda",
                return_value=True,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.enable_dit_layerwise_offload_for_wan_by_default",
                return_value=True,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.get_device_total_memory",
                return_value=memory_gb * 1024**3,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory",
                side_effect=get_available_gpu_memory,
            ),
        ):
            return ServerArgs.from_dict({"model_path": "/fake", **(kwargs or {})})

    def _from_dict_with_task_type(
        self,
        task_type,
        *,
        memory_gb=80,
        kwargs=None,
    ):
        pipeline_config = PipelineConfig()
        pipeline_config.task_type = task_type
        with (
            patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.is_cpu",
                return_value=False,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.is_cuda",
                return_value=True,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.get_device_total_memory",
                return_value=memory_gb * 1024**3,
            ),
            patch(
                "flliper.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory",
                return_value=memory_gb,
            ),
        ):
            return ServerArgs.from_dict({"model_path": "/fake", **(kwargs or {})})

    def test_vae_cpu_offload_defaults_false_for_video_generation(self):
        args = self._from_dict_with_task_type(ModelTaskType.T2V)

        self.assertFalse(args.vae_cpu_offload)

    def test_vae_cpu_offload_defaults_false_on_low_memory_gpu(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            memory_gb=16,
            kwargs={"performance_mode": "memory"},
        )

        self.assertFalse(args.vae_cpu_offload)
        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.image_encoder_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_explicit_vae_cpu_offload_true_is_preserved_by_default_layerwise(
        self,
    ):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={"vae_cpu_offload": True},
        )

        self.assertTrue(args.vae_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components, ["text_encoder", "image_encoder"]
        )

    def test_explicit_component_resident_is_preserved_by_default_layerwise(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={"text_encoder_cpu_offload": False},
        )

        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertEqual(args.layerwise_offload_components, ["image_encoder", "vae"])

    def test_layerwise_components_disable_matching_non_dit_cpu_offloads(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            memory_gb=16,
            kwargs={
                "performance_mode": "manual",
                "dit_cpu_offload": True,
                "text_encoder_cpu_offload": True,
                "image_encoder_cpu_offload": True,
                "vae_cpu_offload": True,
            },
        )
        args.layerwise_offload_components = [
            "text_encoder",
            "image_encoder",
            "video_dit",
            "vae",
        ]
        args._adjust_layerwise_offload_components()

        self.assertTrue(args.layerwise_offload_components)
        # dit_cpu_offload is complementary to DiT layerwise offload (keeps
        # weights off-device during load), so it must be preserved here.
        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.image_encoder_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)

    def test_dit_layerwise_offload_preserves_dit_cpu_offload(self):
        """Combining --dit-cpu-offload with --dit-layerwise-offload must keep both on.

        dit_cpu_offload controls initial residency (host memory), while
        dit_layerwise_offload only swaps layers on/off device at inference.
        Force-disabling dit_cpu_offload here would push the full DiT to GPU at
        load time and OOM low-VRAM cards.
        """
        args = self._from_dict_with_task_type(
            ModelTaskType.T2I,
            memory_gb=32,
            kwargs={
                "dit_cpu_offload": True,
                "dit_layerwise_offload": True,
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertTrue(args.dit_layerwise_offload)
        self.assertEqual(args.layerwise_offload_components, ["dit"])


class TestFSDPShardConditions(unittest.TestCase):
    def test_helpers_match_only_direct_block_entries(self):
        self.assertTrue(
            is_module_list_entry("transformer_blocks.0", "transformer_blocks")
        )
        self.assertFalse(
            is_module_list_entry("transformer_blocks.0.ff.net.0", "transformer_blocks")
        )
        self.assertTrue(
            is_module_list_entry_in(
                "single_transformer_blocks.12",
                ("transformer_blocks", "single_transformer_blocks"),
            )
        )
        self.assertFalse(
            is_module_list_entry_in(
                "single_transformer_blocks.12.attn.to_out.0",
                ("transformer_blocks", "single_transformer_blocks"),
            )
        )

    def test_zimage_condition_keeps_inner_numbered_modules(self):
        self.assertTrue(is_zimage_layer("layers.0.mlp.0", None))
        self.assertTrue(is_zimage_layer("noise_refiner.0.attention.to_out.0", None))
        self.assertFalse(is_zimage_layer("transformer_blocks.0", None))


class TestModelIdResolution(unittest.TestCase):
    def setUp(self):
        _get_config_info.cache_clear()

    def test_model_id_works_after_tilde_expansion(self):
        # simulate the full flow: user passes ~/..., engine expands and resolves
        expanded = os.path.expanduser("~/.cache/huggingface/hub/bbb/snapshots/ccc")
        _get_config_info.cache_clear()
        info = _get_config_info(expanded, model_id="Qwen-Image-2.1")
        self.assertIsNotNone(info)

    def test_hf_cache_snapshot_path_resolves_registered_model(self):
        path = (
            "/root/.cache/huggingface/hub/"
            "models--Qwen--Qwen-Image-2.1-Turbo/"
            "snapshots/142b87e70bc3006937b7093d89ff287b5f59f071"
        )
        info = _get_config_info(path)
        self.assertIsNotNone(info)

    def test_model_id_unknown_falls_back_without_crash(self):
        # unrecognized model_id: should warn and fall back to path-based detection
        # with an unresolvable path, expect RuntimeError from the detector step
        with self.assertRaises((RuntimeError, Exception)):
            _get_config_info("/data/no-such-model", model_id="NonExistentModelXYZ")


class TestPerRoleParallelism(unittest.TestCase):
    """Test per-role parallelism args and get_role_parallelism helper."""

    def test_cli_args_parsed(self):
        """Per-role parallelism args are parsed from CLI."""
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = [
            "--model-path",
            "/fake",
            "--denoiser-tp",
            "2",
            "--denoiser-sp",
            "4",
            "--denoiser-ulysses",
            "2",
            "--denoiser-ring",
            "2",
            "--encoder-tp",
            "1",
            "--decoder-sp",
            "8",
        ]
        args, unknown = parser.parse_known_args(argv)
        self.assertEqual(args.denoiser_tp, 2)
        self.assertEqual(args.denoiser_sp, 4)
        self.assertEqual(args.denoiser_ulysses, 2)
        self.assertEqual(args.denoiser_ring, 2)
        self.assertEqual(args.encoder_tp, 1)
        self.assertEqual(args.decoder_sp, 8)
        self.assertIsNone(args.decoder_tp)


class TestPipelineResolutionCliOverride(unittest.TestCase):
    def setUp(self):
        _get_config_info.cache_clear()

    def test_disable_autocast_is_preserved_after_pipeline_config_resolution(self):
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = [
            "--model-path",
            "Qwen/Qwen-Image-Layered",
            "--disable-autocast",
            "true",
        ]

        with (
            patch.object(sys, "argv", ["flliper"] + argv),
            _mock_cuda_platform(),
        ):
            args, unknown_args = parser.parse_known_args(argv)
            server_args = ServerArgs.from_cli_args(args, unknown_args)

        self.assertTrue(server_args.pipeline_config.disable_autocast)
        self.assertTrue(server_args.disable_autocast)


class TestDisaggTimeoutArgs(unittest.TestCase):

    def test_downstream_wait_timeout_cli_arg_is_parsed(self):
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = [
            "--model-path",
            "/fake",
            "--disagg-downstream-wait-timeout",
            "45",
        ]

        args, _unknown = parser.parse_known_args(argv)
        self.assertEqual(args.disagg_downstream_wait_timeout, 45)

    def test_disagg_timeout_help_uses_current_defaults(self):
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        help_text = parser.format_help()

        self.assertIn("Default: 3600.", help_text)
        self.assertIn("Default: 1800.", help_text)

    def test_disagg_role_alias_cli_arg_is_accepted(self):
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        args, _unknown = parser.parse_known_args(
            ["--model-path", "/fake", "--disagg-role", "denoising"]
        )

        self.assertEqual(args.disagg_role, "denoising")


class TestDisaggTransferBackendArgs(unittest.TestCase):

    def test_transfer_backend_cli_arg_is_parsed(self):
        parser = FlexibleArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = [
            "--model-path",
            "/fake",
            "--disagg-transfer-backend",
            "mock",
        ]

        args, _unknown = parser.parse_known_args(argv)
        self.assertEqual(args.disagg_transfer_backend, "mock")


if __name__ == "__main__":
    unittest.main()
