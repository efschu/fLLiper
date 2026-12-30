# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's image encoder: an image's patches -> the rows of all its tokens in a prompt.

A transformer over the patches of ONE image (14 x 14 pixels each, every patch sees every other one, rotary positions by row and column), whose output is folded 3 x 3 patches to a token and widened to the text's size by
the aligner. In a prompt an image is [start] ([its tokens of a row] [newline]) x rows [end]: the three marks are learned rows of the checkpoint, and :class:`Encoder` gives them with the others, in the order of the prompt.

It is never resident (926 MiB, bf16): the vision lease of Form B (``pdflip/vision_rank_runner``, tower family ``deepseek-v41``) places it on the card for the images of one request. The parameters have the checkpoint's names.

Fremdprojekte: deepseek-ai/DeepSeek-V4.1-Flash-1214 ``inference/vision.py``, ``inference/image_processor.py``, ``inference/model.py merge_image_embeddings`` (MIT) -- the definition, followed operation by operation, but that
the attention gets its four dimensions (with three torch takes the form that writes the 2.5 GiB of scores of a large image out) and the gated unit writes in place."""

from __future__ import annotations

import contextlib
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

#: names of the checkpoint's tensors that are the encoder's
PREFIXES = ("vision.", "aligner.", "image_start", "image_newline", "image_end")
#: hidden-wide blocks of all patches that stand at the widest moment, the attention's second rotation: residual, norm, q/k/v (3), the rotated queries, the keys in fp32 (2), one rotated half, two products and their sum
ATTN_BLOCKS = 12
#: booked on top of every encode: what the first one of a process allocates once (``vision_rank_runner.PIXTRAL_FIRST_ENCODE_BYTES``)
FIRST_ENCODE_BYTES = 16 << 20


def is_weight(name: str) -> bool:
    return name.startswith(PREFIXES)


def tokens_of(n_h: int, n_w: int, ratio: int) -> Tuple[int, int, int]:
    """(rows, columns, tokens in the prompt) of an image of ``n_h`` x ``n_w`` patches."""
    h, w = -(-int(n_h) // ratio), -(-int(n_w) // ratio)
    return h, w, h * (w + 1) + 2


def positions(n_h: int, n_w: int, dim: int, theta: float, device: Any = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [patches, 1, dim]: the first half of the angles by a patch's row, the second by its column."""
    freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    row = torch.arange(n_h, device=device)[:, None].expand(n_h, n_w)
    col = torch.arange(n_w, device=device)[None].expand(n_h, n_w)
    a = (torch.stack([row, col], -1).reshape(-1, 2, 1).float() * freq).flatten(1)
    return a.cos()[:, None], a.sin()[:, None]


def turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The two halves of every head as the parts of complex numbers, in fp32."""
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


class Norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * y).to(x.dtype)


class PatchEmbed(nn.Module):
    def __init__(self, vc: Any):
        super().__init__()
        self.proj = nn.Linear(vc.num_channels * vc.patch_size ** 2, vc.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


def _no_scores(device: torch.device) -> Any:
    """On a card only the forms that never write the scores out: rather an error than some GiB nobody has booked."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


class Attention(nn.Module):
    def __init__(self, vc: Any):
        super().__init__()
        self.heads, self.head_dim = vc.num_attention_heads, vc.hidden_size // vc.num_attention_heads
        self.wqkv, self.wo = nn.Linear(vc.hidden_size, 3 * vc.hidden_size), nn.Linear(vc.hidden_size, vc.hidden_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = int(x.shape[0])
        q, k, v = (t.view(n, self.heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q, k = turn(q, cos, sin), turn(k, cos, sin)
        with _no_scores(x.device):
            o = F.scaled_dot_product_attention(*(t.transpose(0, 1)[None] for t in (q, k, v)))[0]
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class Mlp(nn.Module):
    def __init__(self, vc: Any):
        super().__init__()
        self.w1, self.w2 = nn.Linear(vc.hidden_size, 2 * vc.intermediate_size, bias=False), nn.Linear(vc.intermediate_size, vc.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate, inplace=True).mul_(up))


class Block(nn.Module):
    def __init__(self, vc: Any):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp = Norm(vc.hidden_size), Attention(vc), Norm(vc.hidden_size), Mlp(vc)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class Vit(nn.Module):
    def __init__(self, vc: Any):
        super().__init__()
        self.rope_dim, self.theta = vc.hidden_size // vc.num_attention_heads // 2, float(vc.rope_theta)
        self.patch_embed = PatchEmbed(vc)
        self.blocks = nn.ModuleList(Block(vc) for _ in range(vc.num_hidden_layers))
        self.norm = Norm(vc.hidden_size)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = positions(n_h, n_w, self.rope_dim, self.theta, x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, vc: Any, hidden: int):
        super().__init__()
        self.ratio = vc.downsample_ratio
        self.w1, self.w2 = nn.Linear(vc.hidden_size * self.ratio ** 2, hidden), nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.ratio
        x = F.pad(x.view(n_h, n_w, -1).permute(2, 0, 1), (0, -n_w % r, 0, -n_h % r))              # (an edge that is no multiple of 3 is filled up with zeros)
        return self.w2(F.gelu(self.w1(F.unfold(x[None], r, stride=r)[0].transpose(0, 1))))


def shades(device: Any, dtype: torch.dtype) -> torch.Tensor:
    """What a colour's 256 values are to the encoder: (v / 255 - 1/2) / (1/2), rounded once, as the reference rounds the picture."""
    return ((torch.arange(256, dtype=torch.float32) / 255 - 0.5) / 0.5).to(torch.bfloat16).to(device, dtype)


class Encoder(nn.Module):
    """``encoder(pixel, grid_thw=)`` of ONE image, as the stage calls it: ``pixel`` [patches, 3 x 14 x 14], the colours' values 0 .. 255 in any type, ``grid_thw`` [[1, rows, columns]] of patches; -> [tokens, hidden]."""

    def __init__(self, vc: Any, hidden: int):
        super().__init__()
        self.vision, self.aligner = Vit(vc), Aligner(vc, hidden)
        self.image_start, self.image_newline, self.image_end = (nn.Parameter(torch.empty(hidden)) for _ in range(3))
        self.out_hidden_size = int(hidden)

    @property
    def dtype(self) -> torch.dtype:
        return self.image_start.dtype

    def forward(self, pixel: torch.Tensor, grid_thw: Optional[torch.Tensor] = None) -> torch.Tensor:
        t, n_h, n_w = (int(v) for v in torch.as_tensor(grid_thw).reshape(-1).tolist())
        if t != 1 or int(pixel.shape[0]) != n_h * n_w:
            raise ValueError(f"DeepSeek-V4.1 images: {int(pixel.shape[0])} patches for a grid of {t} x {n_h} x {n_w}")
        h, w, n = tokens_of(n_h, n_w, self.aligner.ratio)
        rows = self.aligner(self.vision(shades(pixel.device, self.dtype)[pixel.int()], n_h, n_w), n_h, n_w)
        out = rows.new_empty((n, self.out_hidden_size))
        out[0], out[-1] = self.image_start, self.image_end
        body = out[1:-1].view(h, w + 1, -1)
        body[:, :w], body[:, w] = rows.view(h, w, -1), self.image_newline
        return out


def work_bytes(patches: int, vc: Any, hidden: int, elem: int = 2) -> int:
    """What :class:`Encoder` allocates at the most for an image of so many patches, beside its weights: the pixels (as the stage brings them, as numbers and as shades), the angles, and the widest of its moments."""
    p, h = int(patches), int(patches) * int(vc.hidden_size) * elem
    pixels = p * int(vc.num_channels) * int(vc.patch_size) ** 2
    angles = 2 * p * (int(vc.hidden_size) // int(vc.num_attention_heads) // 2) * 4
    gated = p * elem * (3 * int(vc.hidden_size) + 2 * int(vc.intermediate_size))                    # residual, norm, both halves, the update
    fold = 4 * h + 3 * (p // int(vc.downsample_ratio) ** 2 + 1) * int(hidden) * elem                # the last rows, padded, folded, turned; two products and the prompt's rows
    return pixels * (elem + 4 + elem) + angles + max(ATTN_BLOCKS * h, gated, fold) + FIRST_ENCODE_BYTES


def build_meta(hf_config: Any, device: torch.device) -> Tuple[nn.Module, Optional[str]]:
    """The encoder with every parameter on meta in bf16, the checkpoint's type (it has no buffers); None: it asks for no attention backend of the runtime's."""
    vc, old = hf_config.vision_config, torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            module = Encoder(vc, int(vc.out_hidden_size))
    finally:
        torch.set_default_dtype(old)
    return module.eval(), None
