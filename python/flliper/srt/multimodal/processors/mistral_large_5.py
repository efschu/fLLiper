"""Images for Mistral Large 5 (NemoChonk): the prompt's image blocks and the pixels, both from mistral_common (nemochonk-1219, f2).

The tokenizer of this family encodes the chat REQUEST itself (``mistral_common``: control tokens are not text, there is no
rendered prompt to split and re-tokenize), and it has its own rules for where an image goes in a turn. So nothing of that is
rebuilt here:

* the front (``entrypoints/openai/serving_chat``) lets the tokenizer encode the request with a STAND-IN image per image part
  (``utils/hf_transformers/mistral_utils.standin_image_url``: 1 x 1 pixel -> the block ``[IMG][IMG_END]``) -- every image block
  sits where mistral_common puts it;
* this processor loads the real images (the runtime's loader: limits, allowed domains, io workers), runs mistral_common's own
  ``ImageEncoder`` on each (resize to the patch grid, normalise, the block ``[IMG] x w [IMG_BREAK] ... [IMG_END]``) and puts the
  real block in the stand-in's place. A control token never comes out of user text, so a block is found by its tokens alone.

One item per image: ``feature`` = the processed pixels [1, 3, H, W] (float32, host), ``image_grid_thw`` = [[1, H / patch,
W / patch]], ``offsets`` = the [IMG] runs (one per token row; the break / end tokens keep their own embeddings). No tower runs
here and nothing touches a card: the rows are computed by the Form B vision lease before the request is admitted
(``pdflip/vision_rank_runner``, tower family ``mistral-pixtral``)."""
from __future__ import annotations

import logging
from array import array
from typing import List, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalProcessorOutput
from flliper.srt.models.mistral_large_5 import MistralLarge5ForCausalLM
from flliper.srt.multimodal.processors.base_processor import BaseMultimodalProcessor, MultimodalSpecialTokens

logger = logging.getLogger(__name__)


def image_blocks(ids: Sequence[int], img: int, img_end: int) -> List[Tuple[int, int]]:
    """[first, last] index of every image block of ``ids``: from an [IMG] to the next [IMG_END], in order."""
    if isinstance(ids, array):
        # nemochonk-1222 (v100): the same search on the places the two tokens stand at (0.3 ms at 550k ids, 6 below)
        v = np.frombuffer(ids, dtype=np.int64)
        starts, ends = np.flatnonzero(v == img), np.flatnonzero(v == img_end)

        def after(at: np.ndarray, i: int) -> int:
            k = int(np.searchsorted(at, i))
            if k == len(at):
                raise ValueError
            return int(at[k])

        first_img, first_end = (lambda i: after(starts, i)), (lambda i: after(ends, i))
    else:
        first_img, first_end = (lambda i: ids.index(img, i)), (lambda i: ids.index(img_end, i))
    blocks, i = [], 0
    while True:
        try:
            i = first_img(i)
        except ValueError:
            return blocks
        try:
            j = first_end(i)
        except ValueError:
            raise ValueError("the prompt holds an image block without its [IMG_END]") from None
        blocks.append((i, j))
        i = j + 1


def img_runs(ids: Sequence[int], first: int, last: int, img: int) -> List[Tuple[int, int]]:
    """The runs of [IMG] inside ``ids[first .. last]`` as inclusive (start, end) pairs: one per token row of the image."""
    runs, start = [], None
    for k in range(first, last + 1):
        if ids[k] == img:
            if start is None:
                start = k
        elif start is not None:
            runs.append((start, k - 1))
            start = None
    if start is not None:
        runs.append((start, last))
    return runs


class MistralLarge5Processor(BaseMultimodalProcessor):
    models = [MistralLarge5ForCausalLM]
    gpu_image_decode = False                       # PIL images for mistral_common; the front process stays off the cards
    #: the tokenizer manager takes ``input_ids`` off this processor's output into the request and sends them once (nemochonk-1222)
    ids_travel_once = True
    #: an image an earlier turn has brought goes on without its pixels (``mistral_image_memo``)
    remembers_images = True

    @staticmethod
    def image_block(ids: Sequence[int], item: MultimodalDataItem) -> Sequence[int]:
        """The image's tokens in a prompt: the runs of [IMG] and the token behind the last one, [IMG_END]."""
        return ids[item.offsets[0][0]:item.offsets[-1][1] + 2]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # the "processor" of a bare-tekken checkpoint IS the transformers tokenizer (utils/hf_transformers/processor); its
        # own ``.tokenizer`` attribute is the mistral_common object the base class would mistake for it
        self._tokenizer = _processor
        vc = hf_config.vision_config
        self.IM_TOKEN_ID = int(vc.image_token_id)
        self.IM_BREAK_ID = int(vc.image_break_token_id)
        self.IM_END_ID = int(vc.image_end_token_id)
        self.patch_size = int(vc.patch_size)
        # A start never dies here: a tokenizer that cannot encode an image makes every IMAGE request a named refusal
        # (HTTP 400), the text server stands.
        self._refusal = ""
        try:
            self._encoder = self._tokenizer.tokenizer.instruct_tokenizer.image_encoder
        except AttributeError:
            self._encoder = None
        if self._encoder is None:
            self._refusal = ("Mistral Large 5 images: the tokenizer has no mistral_common image encoder (tekken.json without "
                             "an image section) -- this checkpoint cannot take images")
        else:
            ids = self._encoder.special_ids
            if (int(ids.img), int(ids.img_break), int(ids.img_end)) != (self.IM_TOKEN_ID, self.IM_BREAK_ID, self.IM_END_ID):
                self._refusal = (f"Mistral Large 5 images: the tokenizer marks an image with {ids}, params.json with "
                                 f"({self.IM_TOKEN_ID}, {self.IM_BREAK_ID}, {self.IM_END_ID})")
        self.mm_tokens = MultimodalSpecialTokens(image_token="[IMG]", image_token_id=self.IM_TOKEN_ID)
        if self._refusal:
            logger.error("%s -- image requests are refused by name, text is served", self._refusal)
            return
        # the front reads this: it asks the tokenizer for stand-in image blocks and hands the ids on (no rendered text)
        self._tokenizer._ml_image_standins = True

    def image_fingerprint(self, server_args) -> bytes:
        """Everything beside an image's own bytes that decides its token block and its pixels (the memo's key,
        ``mistral_image_memo``): the encoder's sizes, the normalisation, the ids, the code that runs it, the checkpoint."""
        import json
        import os

        import cv2
        import mistral_common
        import PIL
        from mistral_common.tokens.tokenizers import image as mc_image

        cfg = self._encoder.image_config
        path = str(getattr(server_args, "tokenizer_path", None) or getattr(server_args, "model_path", None) or "")
        tek = os.path.join(path, "tekken.json")
        stat = os.stat(tek) if os.path.isfile(tek) else None
        return json.dumps({
            "patch": int(cfg.image_patch_size), "max": int(cfg.max_image_size), "merge": int(cfg.spatial_merge_size),
            "tower_patch": self.patch_size, "ids": [self.IM_TOKEN_ID, self.IM_BREAK_ID, self.IM_END_ID],
            "mean": [float(v) for v in mc_image.DATASET_MEAN], "std": [float(v) for v in mc_image.DATASET_STD],
            "alpha": "kept", "mistral_common": str(mistral_common.__version__), "cv2": str(cv2.__version__), "PIL": str(PIL.__version__),
            "model": path, "revision": str(getattr(server_args, "revision", None)),
            "tekken": None if stat is None else [int(stat.st_size), int(stat.st_mtime_ns)]}, sort_keys=True).encode("utf-8")

    def _encode_image(self, image) -> Tuple[List[int], torch.Tensor]:
        """(the image's token block, its pixels [1, 3, H, W]) from mistral_common's encoder."""
        from mistral_common.protocol.instruct.chunk import ImageChunk

        enc = self._encoder(ImageChunk(image=image))
        return [int(t) for t in enc.tokens], torch.from_numpy(enc.image).unsqueeze(0).contiguous()

    async def process_mm_data_async(self, image_data, input_text, request_obj, *args, **kwargs):
        return await self.expand(image_data, input_text)

    async def expand(self, image_data, input_text, known=None) -> MultimodalProcessorOutput:
        """The prompt with every image's real block, one item an image. ``known`` (``mistral_image_memo``): per image what an
        earlier turn found out about it, or None. A known image is not loaded: its item carries the content hash and no
        pixels."""
        if self._refusal:
            raise ValueError(self._refusal)
        if not isinstance(input_text, (list, array)):
            raise ValueError("Mistral Large 5 images: the prompt must arrive as the tokenizer's ids (the chat endpoint encodes "
                             "the request with mistral_common); a text prompt with images is not supported on this model")
        # nemochonk-1222 (v100): an array stays one -- the ids of a long conversation are copied in blocks, not as Python ints (25 ms a turn at 550k tokens with
        # five known images); a list is worked on and answered as a list, as ever
        as_array = isinstance(input_text, array)
        ids = array("q", input_text) if as_array else list(map(int, input_text))
        data = list(image_data or [])
        known = [None] * len(data) if known is None else list(known)
        todo = [d for d, k in zip(data, known) if k is None]
        loaded = iter(())
        if todo:
            # the alpha channel stays: mistral_common lays a transparent image on white itself (the loader's own conversion
            # would drop the channel and show whatever colour lies under it)
            base = await self.fast_load_mm_data(prompt="", multimodal_tokens=self.mm_tokens, image_data=todo,
                                                return_text=False, input_ids=ids, discard_alpha_channel=False)
            loaded = iter(base.images or [])
        blocks = image_blocks(ids, self.IM_TOKEN_ID, self.IM_END_ID)
        if len(blocks) != len(data):
            raise ValueError(f"the prompt holds {len(blocks)} image block(s), the request carries {len(data)} image(s)")
        out = array("q") if as_array else []
        items: List[MultimodalDataItem] = []
        at = 0
        for (first, last), was in zip(blocks, known):
            out.extend(ids[at:first])
            item = MultimodalDataItem(modality=Modality.IMAGE)
            if was is None:
                tokens, item.feature = self._encode_image(next(loaded))
                grid = [1, int(item.feature.shape[-2]) // self.patch_size, int(item.feature.shape[-1]) // self.patch_size]
            else:
                tokens, item.hash, grid = np.frombuffer(was.tokens, dtype=np.int32).tolist(), was.hash, list(was.grid)
            start = len(out)
            out.extend(array("q", tokens) if as_array else tokens)
            item.model_specific_data["image_grid_thw"] = torch.tensor([grid], dtype=torch.int64)
            item.offsets = img_runs(out, start, len(out) - 1, self.IM_TOKEN_ID)
            items.append(item)
            at = last + 1
        out.extend(ids[at:])
        return MultimodalProcessorOutput(mm_items=items, input_ids=out, im_token_id=self.IM_TOKEN_ID)
