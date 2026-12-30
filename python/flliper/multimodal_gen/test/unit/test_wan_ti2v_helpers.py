import unittest
from types import SimpleNamespace

import torch

from flliper.multimodal_gen.configs.pipeline_configs.base import maybe_unpad_latents


class TestWanTI2VHelpers(unittest.TestCase):

    def test_video_latent_sp_padding_is_trimmed_on_time_dim(self):
        batch = SimpleNamespace(raw_latent_shape=(1, 16, 21, 4, 4))
        latents = torch.empty(1, 16, 22, 4, 4)

        trimmed = maybe_unpad_latents(latents, batch)

        self.assertEqual(trimmed.shape, (1, 16, 21, 4, 4))


if __name__ == "__main__":
    unittest.main()
