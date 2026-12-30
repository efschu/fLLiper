# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Cosmos3 config, weight mapping, and sampling params."""

import types
import unittest
from unittest import mock


from flliper.multimodal_gen.runtime.entrypoints.openai.protocol import (
    ImageGenerationsRequest,
    VideoGenerationsRequest,
)
from flliper.multimodal_gen.runtime.loader.component_loaders import scheduler_loader
from flliper.multimodal_gen.runtime.loader.component_loaders.scheduler_loader import (
    SchedulerLoader,
)


class TestCosmos3SchedulerConfig(unittest.TestCase):
    """Verify Cosmos3 scheduler class and flow-shift defaults."""

    def test_scheduler_loader_uses_configured_class_override(self):
        class FakeScheduler:
            def __init__(self, **config):
                self.config = config

        server_args = types.SimpleNamespace(
            pipeline_config=types.SimpleNamespace(
                scheduler_class_override="FlowUniPCMultistepScheduler",
                flow_shift=None,
            )
        )
        with (
            mock.patch.object(
                scheduler_loader,
                "get_diffusers_component_config",
                return_value={"_class_name": "CheckpointScheduler", "foo": "bar"},
            ),
            mock.patch.object(
                scheduler_loader.ModelRegistry,
                "resolve_model_cls",
                return_value=(FakeScheduler, None),
            ) as resolve,
        ):
            scheduler = SchedulerLoader().load_customized("unused", server_args)

        resolve.assert_called_once_with("FlowUniPCMultistepScheduler")
        self.assertEqual(scheduler.config["foo"], "bar")


class TestCosmos3OpenAIProtocol(unittest.TestCase):
    """Verify Cosmos3 modality knobs are exposed by the video HTTP schema."""

    def test_cosmos3_template_fields_remain_extra_fields(self):
        for request_cls in (ImageGenerationsRequest, VideoGenerationsRequest):
            with self.subTest(request_cls=request_cls.__name__):
                self.assertIn("max_sequence_length", request_cls.model_fields)
                self.assertIn("flow_shift", request_cls.model_fields)
                self.assertNotIn("use_duration_template", request_cls.model_fields)
                self.assertNotIn("use_resolution_template", request_cls.model_fields)
                self.assertNotIn("use_system_prompt", request_cls.model_fields)
                self.assertNotIn("use_guardrails", request_cls.model_fields)

    def test_cosmos3_modal_fields_pass_through_as_extras(self):
        for field_name in ("video_path", "video_url"):
            with self.subTest(field_name=field_name):
                self.assertIn(field_name, VideoGenerationsRequest.model_fields)

        modal_values = {
            "generate_sound": True,
            "sound_duration": 3.0,
            "condition_frame_indexes": [0, 2],
            "condition_frame_indexes_vision": [0, 2],
            "condition_video_keep": "last",
            "action_mode": "policy",
            "domain_id": 1,
            "domain_name": "umi",
            "raw_action_dim": 9,
            "action_fps": 30.0,
            "action": [0.0, 1.0],
            "action_view_point": "ego_view",
            "action_normalization": "mean_std",
        }
        req = VideoGenerationsRequest(prompt="test", **modal_values)
        for field_name, value in modal_values.items():
            with self.subTest(field_name=field_name):
                self.assertNotIn(field_name, VideoGenerationsRequest.model_fields)
                self.assertEqual(getattr(req, field_name), value)


if __name__ == "__main__":
    unittest.main()
