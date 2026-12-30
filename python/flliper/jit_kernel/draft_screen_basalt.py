# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): the drafter's vocabulary screen over the head's 2-bit copy, laid out
and read as Basalt reads it (csrc/elementwise/draft_screen_basalt.cuh; Basalt v0.10.0 a4cfc94, MIT, file and function in its header).

The copy is the one this tree makes (srt/speculative/formhp_mtp_draft_vocab.pack_proxy: Basalt's fit, 2-bit levels and an fp16 scale for every 32 weights); :func:`pack` only moves its bits.
So the approximate scores are the same sums as before, and with them the rows that are then scored exactly. Kept are the two best of every 32 rows; before it was the two best of every 64."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TILE = 32            # rows of the copy a block reads (kTile)
KEEP = 2             # rows kept of a tile (kKeep)
WIDTHS = (2048, 3072, 4096)


@cache_once_per_arch
def _jit_draft_screen_module() -> Module:
    return load_jit("draft_screen_basalt", cuda_files=["elementwise/draft_screen_basalt.cuh"], cuda_wrappers=[("draft_screen", "draft_screen")])


def unfit(device: torch.device, hidden: int) -> Optional[str]:
    """Why the kernel cannot serve a head of ``hidden`` values a row on ``device`` (None = it can)."""
    if torch.device(device).type != "cuda":
        return f"device {device} (CUDA only)"
    if int(hidden) not in WIDTHS:
        return f"rows of {hidden} values ({', '.join(str(w) for w in WIDTHS)})"
    return None


def tiles(n: int) -> int:
    return (int(n) + TILE - 1) // TILE


@torch.no_grad()
def pack(lv: torch.Tensor, sc: torch.Tensor, chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """The planar copy (levels uint8 [n, H / 4], scales fp16 [n, H / 32]) in Basalt's order: (int32 [tiles, H / 64, 32, 4], int32 [tiles, H / 64, 32]).
    Word c of a 32-weight group holds its weights 16 c .. 16 c + 15, weight 16 c + 4 i + b at bits 8 b + 2 i; a scale word the scales of its two groups. Rows behind ``n`` are zero."""
    n, h = int(lv.shape[0]), int(lv.shape[1]) * 4
    t, w4 = tiles(n), h // 64
    wq = torch.zeros((t, w4, TILE, 4), dtype=torch.int32, device=lv.device)
    sq = torch.zeros((t, w4, TILE), dtype=torch.int32, device=lv.device)
    step = max(TILE, int(chunk) // TILE * TILE)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        rows, full = r1 - r0, tiles(r1 - r0) * TILE
        p = lv[r0:r1].view(rows, h // 256, 64)
        lev = torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=2).reshape(rows, h // 16, 4, 4)            # [word, i, b]
        by = lev[:, :, 0] | (lev[:, :, 1] << 2) | (lev[:, :, 2] << 4) | (lev[:, :, 3] << 6)                       # [word, b]: the word's bytes, lowest first
        words = torch.zeros((full, h // 16), dtype=torch.int32, device=lv.device)
        words[:rows] = by.contiguous().view(torch.int32).view(rows, h // 16)
        half = torch.zeros((full, h // 32), dtype=torch.int16, device=lv.device)
        half[:rows] = sc[r0:r1].contiguous().view(torch.int16)
        a = r0 // TILE
        wq[a: a + full // TILE] = words.view(-1, TILE, w4, 4).permute(0, 2, 1, 3)
        sq[a: a + full // TILE] = half.view(-1, TILE, w4, 2).permute(0, 2, 1, 3).contiguous().view(torch.int32).view(-1, w4, TILE)
    return wq, sq


@torch.no_grad()
def unpack(wq: torch.Tensor, sq: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """:func:`pack` backwards: (levels uint8 [n, H] one a weight, scales fp16 [n, H / 32]) -- the kernel's reference reads the copy through it."""
    t, w4 = int(wq.shape[0]), int(wq.shape[1])
    by = wq.permute(0, 2, 1, 3).contiguous().view(torch.uint8).view(t * TILE, w4 * 4, 1, 4)
    lev = torch.cat([(by >> (2 * i)) & 3 for i in range(4)], dim=2).view(t * TILE, w4 * 64)
    half = sq.permute(0, 2, 1).contiguous().view(torch.int16).view(t * TILE, w4 * 2).view(torch.float16)
    return lev[: int(n)], half[: int(n)]


def candidates(xq: torch.Tensor, xd: torch.Tensor, xsum: torch.Tensor, wq: torch.Tensor, sq: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(scores float32, rows int64) [R, 2 x tiles]: the two best approximate scores of every 32 rows of the copy for each draft row (the lower row first on a tie). ``xq`` int8 [R, H],
    ``xd`` / ``xsum`` float32 [R, H / 32]: the draft rows as ``_q8_rows_kernel`` writes them."""
    r, m = int(xq.shape[0]), int(wq.shape[0]) * KEEP
    cv = torch.empty((r, m), dtype=torch.float32, device=xq.device)
    ci = torch.empty((r, m), dtype=torch.int64, device=xq.device)
    _jit_draft_screen_module().draft_screen(wq, sq, xq, xd, xsum, int(n), cv, ci)
    return cv, ci


def candidates_reference(xq: torch.Tensor, xd: torch.Tensor, xsum: torch.Tensor, wq: torch.Tensor, sq: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The kernel's answer in torch, read from the copy as it lies there."""
    lev, sc = unpack(wq, sq, n)
    g = int(lev.shape[1]) // 32
    dot = torch.einsum("rgk,ngk->rng", xq.view(-1, g, 32).double(), lev.view(-1, g, 32).double())
    s = (sc.double()[None] * (xd.double()[:, None] * dot - 1.5 * xsum.double()[:, None])).sum(-1).float()
    t = int(wq.shape[0])
    full = torch.full((s.shape[0], t * TILE), float("-inf"), device=s.device)
    full[:, : int(n)] = s
    v, i = full.view(-1, t, TILE).sort(dim=2, descending=True, stable=True)
    base = torch.arange(t, device=s.device)[None, :, None] * TILE
    return v[:, :, :KEEP].reshape(-1, t * KEEP), (i + base)[:, :, :KEEP].reshape(-1, t * KEEP)
