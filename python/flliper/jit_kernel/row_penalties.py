# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-PENALTY): the penalties of a verify window's rows on the card -- csrc/sampling/row_penalties.cuh. The rule and the arithmetic are SGLang's (sgl-project/sglang PRs 52035 and
52054, Apache-2.0), for the chains of at most 16 rows our drafters give, with the logit bias in the same pass."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

#: rows a request (csrc kRowsMax)
ROWS_MAX = 16


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("row_penalties", cuda_files=["sampling/row_penalties.cuh"], cuda_wrappers=[("apply", "host::row_penalties"), ("draft", "host::draft_penalties"), ("commit", "host::row_penalties_commit")])


def load() -> "Module":
    """Compile / load (a CUDA device must exist): before a recording, never inside one."""
    return _jit_module()


def unfit(logits: torch.Tensor, window: torch.Tensor, vocab: int) -> Optional[str]:
    """Why the kernel cannot take these rows, or None."""
    if logits.dim() != 2 or window.dim() != 2 or int(logits.shape[0]) != int(window.numel()) or int(logits.shape[1]) != int(vocab):
        return f"logits {tuple(logits.shape)} for a window {tuple(window.shape)}, vocabulary {vocab}"
    if logits.dtype not in (torch.float32, torch.bfloat16):
        return f"dtype {logits.dtype}"
    if window.dtype not in (torch.int32, torch.int64) or not window.is_contiguous():
        return f"window {window.dtype}"
    per = 16 // logits.element_size()
    if not 1 <= int(window.shape[1]) <= ROWS_MAX or int(vocab) % per or int(logits.stride(0)) % per or int(logits.data_ptr()) % 16:
        return f"{int(window.shape[1])} rows, vocabulary {vocab}, stride {int(logits.stride(0))}"
    return None


def draft_unfit(logits: torch.Tensor, ids: Optional[torch.Tensor], drafts: Optional[torch.Tensor], vocab: int) -> Optional[str]:
    """Why the kernel cannot take a drafter's row, or None."""
    if logits.dim() != 2 or logits.dtype not in (torch.float32, torch.bfloat16) or int(logits.stride(1)) != 1:
        return f"logits {tuple(logits.shape)} {logits.dtype}"
    if ids is None and int(logits.shape[1]) > int(vocab) or ids is not None and (ids.dim() != 1 or int(ids.shape[0]) != int(logits.shape[1]) or ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous()):
        return f"{int(logits.shape[1])} columns, their tokens {None if ids is None else (tuple(ids.shape), ids.dtype)}, vocabulary {vocab}"
    if drafts is not None and (drafts.dim() != 2 or int(drafts.shape[0]) != int(logits.shape[0]) or not 1 <= int(drafts.shape[1]) <= ROWS_MAX or drafts.dtype != torch.int64 or not drafts.is_contiguous()):
        return f"drafts {tuple(drafts.shape)} {drafts.dtype}"
    return None


def apply(logits: torch.Tensor, window: torch.Tensor, seats: torch.Tensor, counts: torch.Tensor, lens: torch.Tensor, frequency: torch.Tensor, presence: torch.Tensor, repetition: torch.Tensor,
          least: torch.Tensor, stops: torch.Tensor, bias: torch.Tensor, biased: torch.Tensor) -> None:
    """``logits`` [requests * rows, vocabulary] in place: row j of request b, its seat ``seats[b]`` in the tables, counts the answer so far and ``window[b, 1..j]``."""
    _jit_module().apply(logits, window, seats, counts, lens, frequency, presence, repetition, least, stops, bias, biased)


def draft(logits: torch.Tensor, ids: Optional[torch.Tensor], drafts: Optional[torch.Tensor], seats: torch.Tensor, counts: torch.Tensor, lens: torch.Tensor, frequency: torch.Tensor, presence: torch.Tensor,
          repetition: torch.Tensor, least: torch.Tensor, stops: torch.Tensor, bias: torch.Tensor, biased: torch.Tensor) -> None:
    """``logits`` [requests, columns] in place: the row a drafter picks its next token from, ``ids`` [columns] the token of each column (None: column = token), ``drafts`` [requests, k] int64 the tokens it
    has proposed since the last accept. A column of -inf stays what it is."""
    none = seats.new_empty((0,))
    _jit_module().draft(logits, none if ids is None else ids, none if drafts is None else drafts, seats, counts, lens, frequency, presence, repetition, least, stops, bias, biased)


def commit(tokens: torch.Tensor, taken: torch.Tensor, seats: torch.Tensor, counts: torch.Tensor, lens: torch.Tensor) -> None:
    """The first ``taken[b]`` of ``tokens`` [requests * rows] (int32 or int64) belong to the answer of request b now."""
    _jit_module().commit(tokens, taken, seats, counts, lens)
