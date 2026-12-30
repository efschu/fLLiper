"""GIL inventory:
the run-mode arena write (arena_pool._backup_arena) gathered this rank's layers
into the stage with TWO python-launched torch ops per layer and side (index +
copy, 4 x L launches and ~7 python ops each, 12 py-spy samples on boot 230t).
The same gather is ONE launch of the hicache pointer/stride kernel the write
already uses for the stage -> arena hop (``launch_all_mla``): pseudo-layer
``l`` (K) / ``L + l`` (V) = the pool's layer buffer, item = one token row.

  src = ptr_src[side, l] + tok_row * cell
  dst = ptr_dst[side, l] + (page * 2 * L * P + p) * cell
      = stage + page * 2 * run + side * run + l * block + p * cell

(run = L * block, block = P * cell): bit-identical to the torch gather, the
bytes move unchanged. Pure plan functions live here so the desk can test them
on a CPU box (``emulate_all_mla`` replays the kernel's pointer math)."""
from __future__ import annotations

from typing import List, Sequence, Tuple


def gather_applicable(cell: int, P: int, L: int, max_element: int = 1024) -> bool:
    """The kernel moves one ``cell``-byte element per item: 16-byte vectors,
    a per-thread LocalStorage of cell/8 B (H47: stays small <= 1 KiB)."""
    cell, P, L = int(cell), int(P), int(L)
    return L > 0 and P > 0 and 0 < cell <= int(max_element) and cell % 16 == 0


def gather_pointers(k_ptrs: Sequence[int], v_ptrs: Sequence[int], stage_ptr: int,
                    block: int, run: int) -> Tuple[List[int], List[int]]:
    """``(ptr_dst, ptr_src)`` of the 2L pseudo-layers: dst = the stage, src =
    the pool's layer buffers (K layers first, then V layers)."""
    L = len(k_ptrs)
    if len(v_ptrs) != L:
        raise ValueError("k/v layer count mismatch")
    stage_ptr, block, run = int(stage_ptr), int(block), int(run)
    dst = [stage_ptr + l * block for l in range(L)] + [stage_ptr + run + l * block for l in range(L)]
    src = [int(p) for p in k_ptrs] + [int(p) for p in v_ptrs]
    return dst, src


def gather_dst_indices(m: int, P: int, L: int):
    """Item (page, p) -> dst item index in ``cell`` units: page * 2 * L * P + p
    (int64 CPU tensor of m * P)."""
    import torch

    m, P, L = int(m), int(P), int(L)
    a = torch.arange(m * P, dtype=torch.int64)
    return (a // P) * (2 * L * P) + (a % P)


def emulate_all_mla(ptr_dst: Sequence[int], idx_dst, ptr_src: Sequence[int], idx_src,
                    stride_src: int, stride_dst: int, element: int) -> None:
    """CPU replay of hicache.cuh ``run_all_mla`` (per item, per layer: copy
    ``element`` bytes from src_ptr[layer] + idx_src * stride to dst_ptr[layer] +
    idx_dst * stride) -- for tests on host tensors only."""
    import ctypes

    isrc = idx_src.tolist()
    idst = idx_dst.tolist()
    for i in range(len(isrc)):
        for layer in range(len(ptr_src)):
            ctypes.memmove(int(ptr_dst[layer]) + idst[i] * int(stride_dst),
                           int(ptr_src[layer]) + isrc[i] * int(stride_src), int(element))
