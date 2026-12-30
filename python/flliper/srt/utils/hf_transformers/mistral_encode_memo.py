# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): a chat turn does not tokenize the whole conversation again.

Finding (22.12., the coding-agent turns): mistral_common encodes every message of the request from the start, every turn, before the scheduler sees the
request, while a turn adds ~800 new tokens. Three recorded agent conversations on this rig's CPU, 160 turns, every one token for token the full path: 191k tokens
72 -> 13 ms, 186k 101 -> 31, 176k 82 -> 29 (what stays is the request's validation and the joining of the lists).

THE CUT is the library's own: ``InstructTokenizer.encode_instruct`` hands every text of a conversation -- a system prompt, a user text, one tool result, one tool
call -- to the base tokenizer as a string of its own (``Tekkenizer.encode(s, bos, eos)``) and joins the id lists; nothing ever merges across two of these strings.
Kept here is exactly that call's result for the WHOLE string: a pure function of the string, so a hit is the full path's answer token for token, whatever else in
the conversation changed (another date in the system prompt, an edited old message, a conversation compacted to half: those strings are other keys). No text is
ever split here. What is not plainly that call -- a string below :data:`MIN_CHARS`, bos / eos wanted, not a str, an error -- takes the full path.

BOUNDED: ``limit_bytes`` of strings + ids, the least recently used first out; a string that alone would fill a quarter of it is not kept.

Fremdprojekte (searched 22.12.): HF tokenizers / tiktoken keep a per-WORD merge cache inside the encoder, which mistral_common's tekken path already has -- the
~0.4 us a token are what is left with it; vLLM and SGLang tokenize the whole prompt a request; llama.cpp's server reuses K/V, not ids. Nothing to take over."""
from __future__ import annotations

import sys
import threading
from array import array
from collections import OrderedDict
from typing import Any, Callable, List

#: shorter strings are encoded: the lookup would not be faster by anything that counts
MIN_CHARS = 256


class EncodeMemo:
    """``memo(s, bos, eos)`` in the place of the base tokenizer's ``encode``. Safe for several threads."""

    def __init__(self, encode: Callable[..., List[int]], limit_bytes: int, min_chars: int = MIN_CHARS):
        self.full = encode
        self.limit, self.min_chars = int(limit_bytes), int(min_chars)
        self._d: "OrderedDict[str, array]" = OrderedDict()
        self._lock = threading.Lock()
        self.bytes = 0
        self.stats = {"hits": 0, "misses": 0, "evicted": 0, "hit_tokens": 0, "miss_tokens": 0}

    @staticmethod
    def cost(s: str, ids: array) -> int:
        return sys.getsizeof(s) + ids.itemsize * len(ids) + 256

    def __call__(self, s: str, bos: bool, eos: bool) -> List[int]:
        if bos or eos or type(s) is not str or len(s) < self.min_chars:
            return self.full(s, bos, eos)
        with self._lock:
            kept = self._d.get(s)
            if kept is not None:
                self._d.move_to_end(s)
                self.stats["hits"] += 1
                self.stats["hit_tokens"] += len(kept)
        if kept is not None:
            return kept.tolist()                     # a list of its own for every caller: the library appends to what it gets
        ids = self.full(s, bos, eos)
        self._keep(s, ids)
        return ids

    def _keep(self, s: str, ids: List[int]) -> None:
        try:
            a = array("i", ids)
        except (TypeError, OverflowError):            # not plain 32-bit ids: never kept
            return
        c = self.cost(s, a)
        with self._lock:
            self.stats["misses"] += 1
            self.stats["miss_tokens"] += len(a)
            if 4 * c > self.limit or s in self._d:
                return
            self._d[s] = a
            self.bytes += c
            while self.bytes > self.limit:
                old, ids_old = self._d.popitem(last=False)
                self.bytes -= self.cost(old, ids_old)
                self.stats["evicted"] += 1

    def __len__(self) -> int:
        return len(self._d)


def install(inner: Any, limit_bytes: int) -> "EncodeMemo | None":
    """Puts a memo before ``inner.encode`` (mistral_common's ``Tekkenizer``; once per instance). None = left alone: no such tokenizer, or ``limit_bytes`` <= 0."""
    if int(limit_bytes) <= 0 or inner is None or type(inner).__name__ != "Tekkenizer":
        return None
    have = getattr(inner, "_flliper_encode_memo", None)
    if have is not None:
        return have
    memo = EncodeMemo(inner.encode, limit_bytes)
    inner.encode = memo
    inner._flliper_encode_memo = memo
    return memo
