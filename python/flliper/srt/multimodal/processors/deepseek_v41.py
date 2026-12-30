# SPDX-License-Identifier: Apache-2.0
"""Images for DeepSeek-V4.1: the chat template writes one placeholder an image, here it becomes the image's tokens, and the picture its patches (``multimodal/deepseek_v41_image``).

Every place of an image has the placeholder's number, its marks too (start, the end of each row, end): which one it is says the model's encoder, whose rows are the whole run's. One item an image: ``feature`` = the patches
[n, 588] uint8 on the host, ``image_grid_thw`` = [[1, rows, columns]] of patches, ``offsets`` = the run, ``hash`` = of the patches and their grid: two blank pictures of other proportions are two images. No encoder runs here and
nothing touches a card: Form B's vision lease computes the rows before the request is admitted (``pdflip/vision_rank_runner``, tower family ``deepseek-v41``).

Fremdprojekte: the way of ``multimodal/processors/mistral_large_5`` (ids in, ids out, known images without their pixels: ``mistral_image_memo``)."""

from __future__ import annotations

import asyncio
import logging
from array import array
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalProcessorOutput
from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM
from flliper.srt.models.deepseek_v41_vision import tokens_of
from flliper.srt.multimodal.deepseek_v41_image import patches
from flliper.srt.multimodal.processors.base_processor import BaseMultimodalProcessor, MultimodalSpecialTokens

logger = logging.getLogger(__name__)

PLACEHOLDER = "<｜deepseek_image｜>"


class DeepseekV41Processor(BaseMultimodalProcessor):
    models = [DeepseekV41ForCausalLM]
    gpu_image_decode = False                                 # (the front stays off the cards)
    #: the tokenizer manager takes ``input_ids`` off this processor's output into the request and sends them once
    ids_travel_once = True
    #: an image an earlier turn has brought goes on without its pixels (``mistral_image_memo``)
    remembers_images = True

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self._tokenizer = _processor                         # (the checkpoint brings no processor: this is its tokenizer)
        self.vc = hf_config.vision_config
        self.IM_TOKEN_ID = int(self.vc.image_token_id)
        self.mm_tokens = MultimodalSpecialTokens(image_token=PLACEHOLDER, image_token_id=self.IM_TOKEN_ID)
        known, self._refusal = self._tokenizer.convert_tokens_to_ids(PLACEHOLDER), ""
        if known != self.IM_TOKEN_ID:                        # (a start never dies here: images are refused by name, text is served)
            self._refusal = f"DeepSeek-V4.1 images: the tokenizer has {PLACEHOLDER} as {known}, the model's config as {self.IM_TOKEN_ID}"
            logger.error("%s -- a request with an image is refused by name, text is served", self._refusal)
        # what the front asks its tokenizer: every request goes on as the ids its chat was encoded to, and the pictures of tool results are taken in the order the template gives the results
        self._tokenizer._ids_are_the_prompt = self._tokenizer._tool_results_in_call_order = True

    def image_fingerprint(self, server_args) -> bytes:
        """Everything beside a picture's own bytes that decides its tokens and patches (the memo's key)."""
        import json

        import PIL

        vc = self.vc
        return json.dumps(["deepseek-v41", vc.patch_size, vc.downsample_ratio, vc.max_image_tokens, vc.min_pixels, vc.max_wh_ratio, self.IM_TOKEN_ID, str(PIL.__version__)]).encode()

    @staticmethod
    def image_block(ids: Sequence[int], item: MultimodalDataItem) -> Sequence[int]:
        """The image's tokens in a prompt."""
        return ids[item.offsets[0][0]: item.offsets[0][1] + 1]

    @staticmethod
    def image_hash(feature: torch.Tensor, grid: Sequence[int]) -> int:
        from flliper.srt.managers.mm_utils import tensor_hash

        return int(tensor_hash([torch.tensor(list(grid), dtype=torch.int64), feature]))

    def _pictures(self, images: Sequence[Any]) -> List[Tuple[torch.Tensor, Tuple[int, int, int], int]]:
        out = []
        for image in images:
            feature, grid = patches(image, self.vc)
            out.append((feature, grid, self.image_hash(feature, grid)))
        return out

    async def process_mm_data_async(self, image_data, input_text, request_obj, *args, **kwargs):
        return await self.expand(image_data, input_text)

    async def expand(self, image_data: Any, input_text: Any, known: Optional[Sequence[Any]] = None) -> MultimodalProcessorOutput:
        """The prompt with every image's tokens, one item an image. ``known`` (``mistral_image_memo``): per image what an earlier turn found out about it, or None; a known image is not loaded, its item has a hash and no
        pixels."""
        if self._refusal:
            raise ValueError(self._refusal)
        ids = self._tokenizer.encode(input_text) if isinstance(input_text, str) else input_text
        as_array, v = isinstance(ids, array), np.frombuffer(ids, np.int64) if isinstance(ids, array) else np.asarray(ids, np.int64)
        data, at = list(image_data or []), np.flatnonzero(v == self.IM_TOKEN_ID).tolist()
        known = [None] * len(data) if known is None else list(known)
        if len(at) < len(data) or at and not data:
            raise ValueError(f"the prompt has {len(at)} place(s) for an image, the request brings {len(data)} image(s)")
        todo, loaded = [d for d, k in zip(data, known) if k is None], iter(())
        if todo:
            base = await self.fast_load_mm_data(prompt="", multimodal_tokens=self.mm_tokens, image_data=todo, return_text=False, input_ids=ids, discard_alpha_channel=False)
            loaded = iter(await asyncio.to_thread(self._pictures, base.images))
        pictures = [next(loaded) if was is None else (None, was.grid, was.hash) for was in known]
        sizes = [tokens_of(grid[1], grid[2], int(self.vc.downsample_ratio))[2] for _feature, grid, _hash in pictures]
        # one placeholder an image; or the prompt has been here before (a rank asks for the pixels once more) and has all of their tokens
        whole = len(at) != len(data)
        if whole and len(at) != sum(sizes):
            raise ValueError(f"the prompt has {len(at)} place(s) for an image, the request brings {len(data)} image(s)")
        first = [at[sum(sizes[:k])] for k in range(len(data))] if whole else at
        out, items, done = array("q"), [], 0
        for place, n, (feature, grid, content) in zip(first, sizes, pictures):
            out.frombytes(v[done: place].tobytes())
            item = MultimodalDataItem(modality=Modality.IMAGE)
            item.feature, item.hash = feature, content
            item.offsets = [(len(out), len(out) + n - 1)]
            item.model_specific_data["image_grid_thw"] = torch.tensor([list(grid)], dtype=torch.int64)
            out.extend([self.IM_TOKEN_ID] * n)
            items.append(item)
            done = place + (n if whole else 1)
        out.frombytes(v[done:].tobytes())
        return MultimodalProcessorOutput(mm_items=items, input_ids=out if as_array else out.tolist(), im_token_id=self.IM_TOKEN_ID)
