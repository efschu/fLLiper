# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5's routed experts of a wide pass, W4A16, with every BF16 activation as two E4M3 halves on the block-scaled FP8 instruction:
csrc/gemm/ml5_experts_halves.cuh (what it computes, how it reads Marlin's packed 4-bit weights as they lie in the arena, whose frame it is). Same operands and same meaning as the two
Marlin products it stands beside; which of the two a pass takes is measured at the boot (srt/layers/moe/ml5_experts_way)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, get_jit_cuda_arch, load_jit, override_jit_cuda_arch

if TYPE_CHECKING:
    from tvm_ffi.module import Module

#: activation rows a tile, moe_align_block_size's block for it; output columns a tile
TILE, COLS = 64, 256


@cache_once_per_arch
def _jit_module() -> "Module":
    a = get_jit_cuda_arch()
    with override_jit_cuda_arch(a.major, a.minor, "a"):                      # the block-scaled FP8 instruction needs the architecture-specific target (sm_120a; PTX ISA, mma)
        return load_jit("ml5_experts_halves", cuda_files=["gemm/ml5_experts_halves.cuh"], cuda_wrappers=[("ml5_experts_halves", "ml5_experts_halves")])


def unfit_device(device: torch.device) -> Optional[str]:
    """Why the kernel cannot run on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    return None if major == 12 else f"compute capability {major}.{minor} (the instruction is sm_120a's)"


def row_bytes(k: int, n: int) -> int:
    """Scratch bytes a padded row takes: the codes and scale bytes of both products' operands (K values and N values)."""
    return 2 * k + k // 32 + 2 * n + n // 32


def unfit(k: int, n: int, scratch_bytes: int) -> Optional[str]:
    """Why experts of K -> N -> K with a scratch of that size cannot run here (None = they can)."""
    if k % COLS or n % COLS:
        return f"K {k}, N {n} off the {COLS} grid"
    if scratch_bytes < TILE * row_bytes(k, n):
        return f"a scratch of {scratch_bytes} B (one tile of {TILE} rows needs {TILE * row_bytes(k, n)})"
    return None


def run(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_padded: torch.Tensor,
        weights: torch.Tensor, out: torch.Tensor, scratch: torch.Tensor, n: int, top_k: int, clamp: float) -> torch.Tensor:
    """``out`` [M * top_k, K] BF16: the rows of the lanes ``sorted_ids`` names = weights[lane] * W2 act(W1 x[lane // top_k]) of their expert; the others stay as they are. ``weights`` float32
    [M, top_k]; the ids as moe_align_block_size gives them for blocks of :data:`TILE` rows (expert -1: stepped over). Launches only."""
    sms = int(torch.cuda.get_device_properties(x.device).multi_processor_count)
    _jit_module().ml5_experts_halves(x, w1, s1, w2, s2, sorted_ids, expert_ids, num_padded, weights, out, scratch, int(n), int(top_k), float(clamp), sms)
    return out


#: the order the kernel's activations are written in inside a run of 16 K values: slot 4 t + u holds the K value 2 t + (0, 8, 1, 9)[u] -- the K order of a Marlin word's nibbles
SLOT_K = tuple(2 * t + (0, 8, 1, 9)[u] for t in range(4) for u in range(4))


@torch.no_grad()
def unpack_ref(w: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """One expert's packed words (Marlin's 4-bit layout, uint32 / int32 [K / 16 * N * 2]) -> the E2M1 codes uint8 [N, K], read the way the kernel reads them."""
    p = w.reshape(-1).to(torch.int64) & 0xFFFFFFFF
    p = p.view(k // 16, n // 64, 32, 4)                                       # [run of 16][64 columns][thread][16 columns]
    out = torch.zeros(n, k, dtype=torch.uint8, device=w.device)
    for th in range(32):
        g, t = th // 4, th % 4
        for sub in range(4):
            q = p[:, :, th, sub]
            even, odd = q & 0x0F0F0F0F, (q >> 4) & 0x0F0F0F0F
            for half, (lo, hi) in enumerate(((0, 16), (8, 24))):              # the column, the column + 8: bytes 0 and 2, bytes 1 and 3
                vals = ((even >> lo) & 15, (odd >> lo) & 15, (even >> hi) & 15, (odd >> hi) & 15)
                cols = torch.arange(n // 64, device=w.device) * 64 + 16 * sub + g + 8 * half
                for u, v in enumerate(vals):
                    ks = torch.arange(k // 16, device=w.device) * 16 + SLOT_K[4 * t + u]
                    out[cols[None, :].expand(k // 16, -1), ks[:, None].expand(-1, n // 64)] = v.to(torch.uint8)
    return out


@torch.no_grad()
def scales_ref(s: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """One expert's scale bytes as they lie ([K / 32][N]) -> uint8 [N, K / 32], read the way the kernel reads them: byte c of the word at 8 g + 4 h is the column g + 8 (4 h + (0, 2, 1, 3)[c])."""
    b = s.reshape(k // 32, n // 64, 64).contiguous().view(torch.uint8) if s.dtype != torch.uint8 else s.reshape(k // 32, n // 64, 64)
    out = torch.zeros(n, k // 32, dtype=torch.uint8, device=s.device)
    for g in range(8):
        for h in range(2):
            for c in range(4):
                col = g + 8 * (4 * h + (0, 2, 1, 3)[c])
                out[torch.arange(n // 64, device=s.device) * 64 + col] = b[:, :, 8 * g + 4 * h + c].T
    return out


@torch.no_grad()
def reference(x: torch.Tensor, codes1: torch.Tensor, sc1: torch.Tensor, codes2: torch.Tensor, sc2: torch.Tensor, clamp: float) -> torch.Tensor:
    """W2 act(W1 x) of one expert in float64 (the activations rounded to BF16 where the model rounds them): what either kernel has to come close to. ``x`` [M, K]."""
    def dense(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64, device=c.device)
        return lut[c.long()] * torch.pow(torch.tensor(2.0, dtype=torch.float64, device=c.device), s.double() - 127).repeat_interleave(32, -1)

    h = (x.double() @ dense(codes1, sc1).T).to(torch.bfloat16)
    a = torch.relu((clamp * torch.tanh(h.float() / clamp)).to(torch.bfloat16)).square()
    return a.double() @ dense(codes2, sc2).T

