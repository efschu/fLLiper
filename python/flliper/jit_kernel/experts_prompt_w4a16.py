# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFEXPERTS): the routed experts of one tier over a prompt's rows, W4A16 with FP16 sums on the tensor cores -- csrc/moe/experts_prompt_w4a16.cuh (what is taken from
Marlin, Apache-2.0, and Basalt v0.10.0, MIT, stands in its header). For the 5090 and the 3080s (sm_80 on), on the arena as ``MarlinExpertBlock`` holds it."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TILE, COLUMNS, STAGE = 64, 256, 64          # rows and columns of a tile, values of K a stage


@cache_once_per_arch
def _jit_experts_prompt_module() -> "Module":
    return load_jit("experts_prompt_w4a16", cuda_files=["moe/experts_prompt_w4a16.cuh"], cuda_wrappers=[(n, n) for n in ("experts_prompt_w4a16", "experts_prompt_w4a16_beside", "experts_prompt_table_bytes")])


def unfit(arena: Any, device: torch.device) -> Optional[str]:
    """Why the kernels cannot run this arena on ``device`` (None = they can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return f"compute capability {major}.{minor} (8.0+)"
    return unfit_block(arena)


def unfit_block(arena: Any) -> Optional[str]:
    """The arena's half of :func:`unfit`: gated NVFP4 experts in Marlin's layout, of sizes the tiles divide."""
    w13, w2, s13, gs13 = (getattr(arena, f, None) for f in ("w13", "w2", "s13", "gs13"))
    if w13 is None or w2 is None or s13 is None or gs13 is None or getattr(arena, "gs2", None) is None:
        return "no NVFP4 block (a global scale is missing)"
    if any(getattr(arena, f, None) is not None for f in ("z13", "z2", "g13idx", "g2idx", "sort13", "sort2")):
        return "zero points or an activation order"
    k, i = int(w13.shape[1]) * 16, int(w2.shape[1]) * 16
    if int(w13.shape[2]) != 4 * i or int(w2.shape[2]) != 2 * k or tuple(s13.shape[1:]) != (k // 16, 2 * i) or s13.element_size() != 1:
        return f"no gated NVFP4 expert: w13 {tuple(w13.shape)}, w2 {tuple(w2.shape)}, s13 {tuple(s13.shape)}"
    if k % COLUMNS or 2 * i % COLUMNS or i % STAGE or not 0 < int(w13.shape[0]) < 1024:
        return f"{int(w13.shape[0])} experts of {k} -> {i} (the tiles want multiples of {COLUMNS} and {COLUMNS // 2}, fewer than 1024 experts)"
    return None


def unfit_beside(arena: Any, block: Any) -> Optional[str]:
    """Why ``block`` cannot be the second arena of a call over ``arena`` (None = it can): the same experts' shape, together fewer than 1024 places."""
    why = unfit_block(block)
    if why is not None:
        return f"the block beside: {why}"
    if tuple(block.w13.shape[1:]) != tuple(arena.w13.shape[1:]) or tuple(block.w2.shape[1:]) != tuple(arena.w2.shape[1:]):
        return f"experts of another shape beside: {tuple(block.w13.shape)} to {tuple(arena.w13.shape)}"
    n = int(arena.w13.shape[0]) + int(block.w13.shape[0])
    return f"{n} places in both (fewer than 1024)" if n >= 1024 else None


def table_bytes(rows: int, topk: int, experts: int) -> int:
    """pfx::table_bytes: the tiles, the sorted pairs, the rows' and the activations' largest magnitudes."""
    return 16 + 16 * (rows * topk // TILE + experts + 1) + 4 * (2 * rows * topk + rows) + 16


def run(x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, table: torch.Tensor, h: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    _jit_experts_prompt_module().experts_prompt_w4a16(x, ids, weight, arena.w13, arena.s13, arena.gs13, arena.w2, arena.s2, arena.gs2, table, h, y, out)


def run_beside(x: torch.Tensor, arena: Any, block: Any, ids: torch.Tensor, weight: torch.Tensor, table: torch.Tensor, h: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """:func:`run` over two arenas: an id from the number of ``arena``'s places on is one of ``block``."""
    _jit_experts_prompt_module().experts_prompt_w4a16_beside(x, ids, weight, arena.w13, arena.s13, arena.gs13, arena.w2, arena.s2, arena.gs2, block.w13, block.s13, block.gs13, block.w2, block.s2, block.gs2,
                                                             table, h, y, out)


def reference(x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype = torch.float64) -> tuple:
    """The same sum in ``dtype``, and the sum of its terms' magnitudes (what the tolerance contract measures an error by)."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=dtype, device=x.device)
    used = torch.unique(ids[ids >= 0]).tolist()
    out, mag = (torch.zeros(x.shape, dtype=dtype, device=x.device) for _ in range(2))
    k, i = int(arena.w13.shape[1]) * 16, int(arena.w2.shape[1]) * 16

    def dense(w, s, gs, n, kk):
        nat = L.weight_marlin_to_native(w[None], n, kk)[0]
        codes = torch.stack((nat & 15, nat >> 4), dim=-1).view(n, kk).long()
        scale = L.scales_marlin_to_rowmajor(s[None], n, kk // 16)[0].to(torch.float32).to(dtype)
        return lut[codes] * scale.repeat_interleave(16, -1) * L.global_scale_marlin_to_f32(gs).to(dtype)

    for e in used:
        g_u, down = dense(arena.w13[e], arena.s13[e], arena.gs13[e], 2 * i, k), dense(arena.w2[e], arena.s2[e], arena.gs2[e], k, i)
        r, j = torch.nonzero(ids == e, as_tuple=True)
        gu = x[r].to(dtype) @ g_u.t()
        act = gu[:, :i] * torch.sigmoid(gu[:, :i]) * gu[:, i:]
        w = weight[r, j].to(dtype)[:, None]
        out.index_add_(0, r, act @ down.t() * w)
        mag.index_add_(0, r, act.abs() @ down.abs().t() * w.abs())
    return out, mag
