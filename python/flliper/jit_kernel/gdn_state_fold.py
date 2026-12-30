"""qwen-v100-1223 (FORMHP-GDN-ASIDE): the rows a check pass had accepted, folded into the GDN states of all layers by a few blocks, so that another stream's kernels run beside it.

Why and how: the head of ``csrc/mamba/gdn_state_fold.cuh``. It does the work of ``gdn_replayssm_compact_commit_kernel`` (layers/attention/fla/gdn_replayssm_spec_decode.py) on the same pool, between
the same two launches that move the ring's cursors; who calls it and on which stream: ``layers/attention/formhp_commit_graph.py``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 64   # sessions of a commit


@cache_once_per_arch
def _jit_gdn_state_fold_module(key_dim: int, value_dim: int, ring: int) -> Module:
    return load_jit(
        "gdn_state_fold", str(int(key_dim)), str(int(value_dim)), str(int(ring)),
        cuda_files=["mamba/gdn_state_fold.cuh"],
        cuda_wrappers=[("gdn_state_fold", "gdn_state_fold")],
        extra_cuda_cflags=[f"-DGSF_K={int(key_dim)}", f"-DGSF_V={int(value_dim)}", f"-DGSF_L={int(ring)}"],
    )


def unfit(state: torch.Tensor, d: torch.Tensor, k: torch.Tensor, g: torch.Tensor, d_low: Optional[torch.Tensor], k_low: Optional[torch.Tensor], sessions: int) -> Optional[str]:
    """Why the kernel cannot fold this pool (None = it can)."""
    if state.device.type != "cuda":
        return f"the pool is on {state.device}"
    low = [t for t in (d_low, k_low) if t is not None]
    if state.dtype != torch.float32 or g.dtype != torch.float32 or any(t.dtype != torch.bfloat16 for t in [d, k] + low) or len(low) == 1:
        return f"state {state.dtype}, ring {d.dtype} / {k.dtype} / {g.dtype}, {len(low)} low parts (written for a float32 state and a bfloat16 ring)"
    kk, v, ring = int(state.shape[4]), int(state.shape[3]), int(d.shape[3])
    if not 64 <= kk <= 1024 or kk % 32 or v % 32 or ring & (ring - 1) or ring % (kk // 32) or not 1 <= int(sessions) <= MAX_ROWS or int(state.shape[2]) % int(k.shape[2]):
        return f"heads of {v} x {kk}, a ring of {ring}, {sessions} sessions, {tuple(k.shape)} keys"
    for t in [state, d, k] + low:
        if t.stride(4) != 1 or t.stride(3) != t.shape[4] or t.stride(2) != t.shape[3] * t.shape[4]:
            return "a head does not lie in one piece"
    return None


def load(state: torch.Tensor, d: torch.Tensor) -> Module:
    """Compile / load the module for this pool: eagerly, never inside a capture."""
    return _jit_gdn_state_fold_module(int(state.shape[4]), int(state.shape[3]), int(d.shape[3]))


def fold(state: torch.Tensor, d: torch.Tensor, k: torch.Tensor, g: torch.Tensor, d_low: Optional[torch.Tensor], k_low: Optional[torch.Tensor], held: torch.Tensor, first: torch.Tensor,
         due: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor, kept: torch.Tensor, snaps: Optional[torch.Tensor], steps: Optional[torch.Tensor], blocks: int) -> None:
    """One fold on the current stream; the arguments' shapes stand at ``gdn_state_fold`` in the .cuh. Only the states are written: nothing is allocated, the ring's cursors are read."""
    load(state, d).gdn_state_fold(state, d, k, g, d_low, k_low, held, first, due, slots, rows, kept, snaps, steps, int(blocks))
