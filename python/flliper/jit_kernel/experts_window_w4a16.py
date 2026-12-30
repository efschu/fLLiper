# SPDX-License-Identifier: Apache-2.0
"""v100-1223 (FORMHP-WINDOW-ONE): a card's expert pass of a decode window in one kernel start, W4A16 -- csrc/moe/experts_window_w4a16.cuh (why, how and what it is made of stands in its head). For the
3080s and the 5090 (sm_80 on), on the arena as ``MarlinExpertBlock`` holds it: NVFP4 with gated SwiGLU, MXFP4 with the clamped relu2, whatever the sizes. Who calls it: srt/layers/moe/formhp_window_one."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Tuple, Union

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

#: the widest call: rows, places a row, places of the arena (wex::ROWS, TOPK, SLOTS); the columns of an item and the values of K a stage; counters in front of the packs' own (wex::READY)
MAX_ROWS, MAX_TOPK, MAX_EXPERTS, TILE, HEAD_WORDS = 64, 16, 1024, 128, 3


class Shape(NamedTuple):
    """What the kernel is compiled for."""

    k: int                 # values of a row
    i: int                 # activations of an expert
    gated: bool            # gate | up and SwiGLU, else one first matrix and relu(c tanh(x / c))^2
    e8m0: bool             # a power of two for 32 values (MXFP4), else an E4M3 scale for 16 and a factor a matrix (NVFP4)
    clamp: float = 0.0     # c

    def __str__(self) -> str:
        return f"{'MXFP4' if self.e8m0 else 'NVFP4'} {self.k} -> {self.i}, {'SwiGLU' if self.gated else f'relu2 clamped at {self.clamp:g}'}"


def shape_of(arena: Any, kind: Any = None) -> Union[Shape, str]:
    """The shape of a MarlinExpertBlock's experts, or why the kernel is not for them. ``kind``: expfmt's ExpertKind (None = gated SwiGLU)."""
    w1, w2, s1, s2, g1, g2 = (getattr(arena, f, None) for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"))
    if any(t is None for t in (w1, w2, s1, s2)) or w1.dim() != 3 or w2.dim() != 3:
        return "no stack of Marlin experts"
    if any(getattr(arena, f, None) is not None for f in ("z13", "z2", "g13idx", "g2idx", "sort13", "sort2")):
        return "zero points or an activation order"
    if w1.element_size() != 4 or s1.element_size() != 1 or s2.element_size() != 1:
        return f"codes {w1.dtype}, scales {s1.dtype}: neither NVFP4 nor MXFP4"
    gated, clamp = True, 0.0
    if kind is not None and not kind.gated:
        if str(kind.activation) != "clamped_relu2" or not float(kind.clamp) > 0:
            return f"experts of the kind {kind.key}"
        gated, clamp = False, float(kind.clamp)
    k, i, n1 = int(w1.shape[1]) * 16, int(w2.shape[1]) * 16, int(w1.shape[2]) // 2
    e8m0 = s1.dtype == torch.float8_e8m0fnu
    group = 32 if e8m0 else 16
    if (g1 is None) != e8m0 or (g2 is None) != e8m0:
        return "scales and factors of no format it reads"
    if (n1 != i * (1 + gated) or int(w2.shape[2]) != 2 * k or tuple(s1.shape[1:]) != (k // group, n1) or tuple(s2.shape[1:]) != (i // group, k)
            or not int(w1.shape[0]) == int(w2.shape[0]) == int(s1.shape[0]) == int(s2.shape[0])):
        return f"w13 {tuple(w1.shape)}, s13 {tuple(s1.shape)}, w2 {tuple(w2.shape)}, s2 {tuple(s2.shape)}: not {'gated' if gated else 'plain'} experts of 4 bit with a scale for {group} values"
    if k % TILE or i % TILE or n1 % TILE or not 0 < int(w1.shape[0]) <= MAX_EXPERTS:
        return f"{int(w1.shape[0])} experts of {k} -> {i} (multiples of {TILE}, at most {MAX_EXPERTS} experts)"
    return Shape(k, i, gated, e8m0, clamp)


def unfit_device(device: torch.device) -> Optional[str]:
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    return None if major >= 8 else f"compute capability {major}.{minor} (8.0 on)"


@cache_once_per_arch
def _module(k: int, i: int, gated: bool, e8m0: bool) -> "Module":
    return load_jit("experts_window_w4a16", str(k), str(i), str(int(gated)), str(int(e8m0)), cuda_files=["moe/experts_window_w4a16.cuh"],
                    cuda_wrappers=[(n, n) for n in ("experts_window_w4a16", "experts_window_words")],
                    extra_cuda_cflags=[f"-DWEX_K={k}", f"-DWEX_I={i}", f"-DWEX_GATED={int(gated)}", f"-DWEX_E8M0={int(e8m0)}"])


def load(shape: Shape) -> "Module":
    """Compile / load for these experts: eagerly, never inside a capture."""
    return _module(shape.k, shape.i, shape.gated, shape.e8m0)


def words(rows: int, topk: int) -> int:
    """int64 counters of a call (wex::READY + the packs it can have). Zero before the first call on them, the kernel's own after it; one call at a time."""
    return HEAD_WORDS + rows * topk


def run(shape: Shape, x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, h: torch.Tensor, counters: torch.Tensor, out: torch.Tensor, blocks: int = 0) -> None:
    """out [rows, K] FP32 = every row's sum over its places with ids >= 0 of weight * W2 act(W1 x). ``h``: 16 bit [rows * topk, I], scratch. One launch on the current stream."""
    load(shape).experts_window_w4a16(x, ids, weight, arena.w13, arena.s13, arena.gs13, arena.w2, arena.s2, arena.gs2, h, counters, out, float(shape.clamp or 1.0), int(blocks))


def reference(shape: Shape, x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype = torch.float64) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same sum in ``dtype`` from the arena's bits, and the sum of its terms' magnitudes (what the tolerance contract measures an error by)."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=dtype, device=x.device)
    group = 32 if shape.e8m0 else 16

    def dense(w, s, g, n, k):
        nat = L.weight_marlin_to_native(w[None], n, k)[0]
        codes = torch.stack((nat & 15, nat >> 4), dim=-1).view(n, k).long()
        if shape.e8m0:                                       # the same places as an E4M3 scale's, the byte is the exponent
            at = L._scale_gather_table(n, k // group).to(s.device).long()
            scale = torch.exp2(s.reshape(-1).view(torch.uint8)[at].reshape(n, k // group).to(dtype) - 127)
            return lut[codes] * scale.repeat_interleave(group, -1)
        scale = L.scales_marlin_to_rowmajor(s[None], n, k // group)[0].to(torch.float32).to(dtype)
        return lut[codes] * scale.repeat_interleave(group, -1) * L.global_scale_marlin_to_f32(g).to(dtype)

    out, mag = (torch.zeros(x.shape, dtype=dtype, device=x.device) for _ in range(2))
    for e in torch.unique(ids[ids >= 0]).tolist():
        g1, g2 = (None, None) if shape.e8m0 else (arena.gs13[e], arena.gs2[e])
        first, second = dense(arena.w13[e], arena.s13[e], g1, shape.i * (1 + shape.gated), shape.k), dense(arena.w2[e], arena.s2[e], g2, shape.k, shape.i)
        r, j = torch.nonzero(ids == e, as_tuple=True)
        y = x[r].to(dtype) @ first.t()
        act = y[:, : shape.i] * torch.sigmoid(y[:, : shape.i]) * y[:, shape.i:] if shape.gated else torch.relu(shape.clamp * torch.tanh(y / shape.clamp)) ** 2
        w = weight[r, j].to(dtype)[:, None]
        out.index_add_(0, r, act @ second.t() * w)
        mag.index_add_(0, r, act.abs() @ second.abs().t() * w.abs())
    return out, mag
