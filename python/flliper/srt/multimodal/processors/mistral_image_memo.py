# SPDX-License-Identifier: Apache-2.0
"""An image the conversation already carried costs no pixel work on a later turn (nemochonk-1222, line v100).

Finding (22.12., the coding agent, 148-154k prompt tokens with 5 screenshots; boot_nemochonk_formb5_v100_29e490000e_pdv100cand_1222_081535): the time from
the HTTP request to the scheduler (FORMHP-PFGAP recv_ms) is 425 ms with the images and 126 ms without, EVERY turn: mistral_common decoded, resized and normalised
each image of the history again, the pixels (16.0 MB for 1920 x 1080) went to the rank through /dev/shm, and the rank hashed them -- for images whose rows it then took
from its own cache (``W102 PdFlipVisionStage EMB-CACHE HIT ... no pixel fetch, no tower``, 7 of 7 later turns). CPU, one 1920 x 1080 PNG: decode 20 ms, resize +
normalise 21, hash 7, to the rank 9.

What a later turn needs of a known image is its token block, its grid and the content hash of its pixels (the pad value that keys the prefix, the key of the rank's row
cache). That is what is kept here -- 7 KB for a 1920 x 1080 image, never its pixels -- under sha256(everything that decides the result + the image's COMPLETE source
bytes). A known image leaves the front WITHOUT pixels. The rank side is the tree's own (S66 P-KNOWN-IMAGE, ``pdflip/p_known_image``): it takes the rows it encoded
before, and where it has none any more it asks this process for the pixels of that request (``PdFlipMmFeatureFetchReq``), holds the request until they came and checks
their content hash -- an image never goes on without its rows.

Not kept, always the full path: an image that is not inline (http, a file: its bytes may change under the name), a request with the caller's own hashes, a session.
Only immutable values are kept (int, tuple, bytes); every request gets its own lists and tensors.

Looked at first: ``pdflip/d_mm_item_cache`` (this tree; its key and its source rule are used here, its hit path is Qwen-VL's: one bracketed placeholder an image, M-RoPE,
all images known or none); vLLM's ``MultiModalProcessorCache`` / ``mm_processor_cache_gb`` (Apache-2.0; keeps the processed PIXELS in shared memory for its own
processor classes -- bigger and bound to its request form)."""
from __future__ import annotations

import collections
import logging
import os
import time
from typing import Any, List, Optional, Tuple

import msgspec
import numpy as np

logger = logging.getLogger(__name__)

TAG = "MISTRAL-IMAGE-MEMO"
ENV = "FLLIPER_ML5_IMAGE_MEMO_MIB"
DEFAULT_MIB = 8
#: what an entry costs beside its token block: the key (sha256 hex), the struct, the dict node
ENTRY_BYTES = 512


class KnownImage(msgspec.Struct, frozen=True, kw_only=True):
    """What a later turn needs of an image. Immutable: nothing a request does to its own copy reaches this."""

    hash: int                    #: ``hash_feature(pixels)``, the very value the rank would compute
    grid: Tuple[int, int, int]   #: image_grid_thw
    tokens: bytes                #: the image's token block, int32


def limit_mib(env: Optional[dict] = None) -> int:
    e = os.environ if env is None else env
    try:
        return int(str(e.get(ENV, "") or DEFAULT_MIB).strip())
    except ValueError:
        logger.warning("%s: %s=%r is no number, %d MiB", TAG, ENV, e.get(ENV), DEFAULT_MIB)
        return DEFAULT_MIB


def off_reason(server_args: Any, env: Optional[dict] = None) -> str:
    """Empty when images may leave this process without their pixels, else why not."""
    from flliper.srt.formhp_vision import formhp_vision_lease_active
    from flliper.srt.pdflip.d_mm_item_cache import hash_reason

    if limit_mib(env) <= 0:
        return f"{ENV}=0"
    if not formhp_vision_lease_active(env):
        return "no Form B vision lease: only its rank side can ask for the pixels of an image it does not know"
    if int(getattr(server_args, "tokenizer_worker_num", 1) or 1) != 1:
        return "tokenizer_worker_num > 1: the rank's question for pixels reaches one front process only"
    return hash_reason(server_args)


def build(*, server_args: Any, mm_processor: Any, env: Optional[dict] = None) -> Optional["MistralImageMemo"]:
    """The memo of this front process, or None: another model's processor (silently), or named why not."""
    if getattr(mm_processor, "remembers_images", False) is not True or mm_processor._refusal:      # (Mistral Large 5, DeepSeek-V4.1)
        return None
    why = off_reason(server_args, env)
    if why:
        logger.info("%s off: %s -- every image of a request is processed on every turn", TAG, why)
        return None
    memo = MistralImageMemo(mm_processor, mm_processor.image_fingerprint(server_args), limit_mib(env) << 20)
    logger.info("%s on: at most %d MiB of host RAM in the front process (about 7 KB for a 1920x1080 image: token block, grid, content hash; its 16 MB of pixels are not "
                "kept). A known image goes to the rank without pixels; its rows are in the rank's own cache (FLLIPER_PDFLIP_VISION_EMB_CACHE_MB)", TAG, limit_mib(env))
    return memo


class MistralImageMemo:
    """In the tokenizer manager's item-cache place (``p_known_image_cache``); touched only on its event loop."""

    def __init__(self, processor: Any, fingerprint: bytes, limit_bytes: int):
        self._p = processor
        self._fingerprint = bytes(fingerprint)
        self.limit = int(limit_bytes)
        self._known: "collections.OrderedDict[str, KnownImage]" = collections.OrderedDict()
        self.bytes = self.hits = self.misses = self.dropped = 0

    # -- the store -------------------------------------------------------------------------------------------------------
    def key(self, image: Any) -> Optional[str]:
        """sha256 over the fingerprint and the image's complete source; None = the source is a name, not the bytes."""
        from flliper.srt.pdflip.d_mm_item_cache import image_key, image_source_bytes

        source = image_source_bytes(image)
        return None if source is None else image_key(fingerprint=self._fingerprint, source=source)

    def get(self, key: Optional[str]) -> Optional[KnownImage]:
        known = None if key is None else self._known.get(key)
        if known is not None:
            self._known.move_to_end(key)
        return known

    def put(self, key: str, known: KnownImage) -> None:
        size = len(known.tokens) + ENTRY_BYTES
        if key in self._known or size > self.limit:
            return
        self._known[key] = known
        self.bytes += size
        while self.bytes > self.limit:
            _, old = self._known.popitem(last=False)
            self.bytes -= len(old.tokens) + ENTRY_BYTES
            self.dropped += 1

    # -- a request -------------------------------------------------------------------------------------------------------
    def keys(self, obj: Any) -> Optional[List[Optional[str]]]:
        """One key an image of the request (None: processed in full); None = the whole request takes the full path."""
        from flliper.srt.managers.io_struct import GenerateReqInput

        if not isinstance(obj, GenerateReqInput) or not isinstance(obj.image_data, list) or not obj.image_data:
            return None
        if obj.mm_hashes or obj.video_data or obj.audio_data or obj.session_params or getattr(obj, "session_id", None):
            return None
        keys = [self.key(image) for image in obj.image_data]
        return keys if any(k is not None for k in keys) else None

    async def process(self, *, obj: Any, prompt: Any, compact_ids: Any = None, max_req_input_len: Any = None):
        """``process_mm_data_async``'s output for this request, known images without their pixels."""
        from flliper.srt.managers.mm_utils import hash_feature

        t0 = time.perf_counter()
        keys = self.keys(obj)
        if keys is None:
            return await self._p.process_mm_data_async(image_data=obj.image_data, audio_data=obj.audio_data, input_text=prompt, request_obj=obj,
                                                       max_req_input_len=max_req_input_len)
        known = [self.get(k) for k in keys]
        out = await self._p.expand(obj.image_data, prompt, known)
        for key, was, item in zip(keys, known, out.mm_items):
            if key is None or was is not None:
                continue
            if item.hash is None:
                item.hash = int(hash_feature(item.feature))        # the rank's own function on the same pixels: it does not hash them again
            block = self._p.image_block(out.input_ids, item)
            self.put(key, KnownImage(hash=item.hash, grid=tuple(int(v) for v in item.model_specific_data["image_grid_thw"].reshape(-1).tolist()),
                                     tokens=np.asarray(block, dtype=np.int32).tobytes()))
        n = sum(k is not None for k in known)
        self.hits += n
        self.misses += len(known) - n
        logger.info("%s rid=%s images=%d known=%d (sent without pixels) new=%d ms=%.1f | kept %d images, %.2f of %d MiB, dropped %d; since boot known %d new %d", TAG,
                    obj.rid, len(known), n, len(known) - n, (time.perf_counter() - t0) * 1e3, len(self._known), self.bytes / (1 << 20), self.limit >> 20, self.dropped,
                    self.hits, self.misses)
        return out
