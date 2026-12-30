# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-SEATPUT): the rows of a prompt that go to a card which takes only those with a place on its experts -- csrc/moe/seat_rows_put.cuh."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_SUB, NAMES = 8192, ("seat_rows_scan", "seat_rows_put")


@cache_once_per_arch
def _jit_seat_rows_module() -> "Module":
    return load_jit("seat_rows_put", cuda_files=["moe/seat_rows_put.cuh"], cuda_wrappers=[(n, n) for n in NAMES])


def launchers() -> Tuple[Any, Any]:
    """(scan, put). A call takes a few microseconds and waits for nothing: it keeps the interpreter's lock, which tvm_ffi gives away at every call unless told otherwise -- the thread that queues a
    prompt would wait to get it back from whoever else computes in Python."""
    m = _jit_seat_rows_module()
    fns = tuple(getattr(m, n) for n in NAMES)
    for f in fns:
        if hasattr(f, "release_gil"):
            f.release_gil = False
    return fns


def scan(ids: torch.Tensor, tier: torch.Tensor, code: int, sub: int, ridx: torch.Tensor, n: torch.Tensor, n_host: torch.Tensor) -> None:
    launchers()[0](ids, tier, int(code), int(sub), ridx, n, int(n_host.data_ptr()))


def put(slot: int, slot_bytes: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, ridx: torch.Tensor, n: torch.Tensor, sink: torch.Tensor, seq: int, chunk: int, chunks: int,
        blocks: int = 0) -> None:
    launchers()[1](int(slot), int(slot_bytes), h, ids, w, ridx, n, sink, int(seq), int(chunk), int(chunks), int(blocks))
