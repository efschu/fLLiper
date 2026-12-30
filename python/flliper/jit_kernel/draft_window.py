# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-CELLS): the DFlash draft's attention -- a session's eight draft rows over the last 2048 positions of its context, int8 cells with their scales, and over each other -- in one
launch (after Basalt v0.10.0's gqa_window_attn_segs, MIT). The CUDA source is ``csrc/attention/draft_window.cuh`` (origin, adaptations and notices in its head)."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 128
ROWS = 8                   # draft rows a session (csrc: RT)
HEADS_A_BLOCK = 2          # K/V heads a block (csrc: HB)
MOST_PARTS = 32
ROOM = 101376              # shared memory a block can have on the smallest of the cards this is for (sm_86, sm_89)


@cache_once_per_arch
def _jit_draft_window_module(heads: int, kv_heads: int) -> "Module":
    return load_jit(
        "draft_window", str(int(heads)), str(int(kv_heads)),
        cuda_files=["attention/draft_window.cuh"],
        cuda_wrappers=[("draft_window_attend", "draft_window_attend")],
        extra_cuda_cflags=[f"-DDWN_G={int(heads) // int(kv_heads)}", f"-DDWN_KV={int(kv_heads)}"],
    )


def room_bytes(width: int, parts: int) -> int:
    """A block's shared memory (csrc: room_bytes): a stage of 64 cells as FP16, the part's slots."""
    return 2 * HEADS_A_BLOCK * 64 * HEAD_DIM * 2 + 16 + 64 * ((int(width) + 15) // 16 // int(parts) + 2)


def unfit_shape(heads: int, kv_heads: int, head_dim: int, width: Optional[int], rows: int = ROWS) -> Optional[str]:
    """Why the kernel cannot serve an attention of this shape, on any card (None = it can). ``width``: the context cells a row may look at, None = all of them."""
    g = int(heads) // max(1, int(kv_heads))
    if int(rows) != ROWS:
        return f"{rows} draft rows a session (the kernel is made for {ROWS})"
    if int(head_dim) != HEAD_DIM or int(kv_heads) < 2 or int(kv_heads) % HEADS_A_BLOCK or int(heads) % int(kv_heads) or g % 2 or g > 16:
        return f"{heads} heads over {kv_heads} of {head_dim} (an even number up to 16 of query heads a K/V head, an even number of these, of {HEAD_DIM})"
    if not width or int(width) <= 0:
        return "no window: the draft reads all of its context"
    if room_bytes(int(width), 1) > ROOM:
        return f"a window of {width} cells (a block would need {room_bytes(int(width), 1)} bytes of shared memory)"
    return None


def unfit_card(device: torch.device) -> Optional[str]:
    """Why ``device`` cannot run it (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, _minor = torch.cuda.get_device_capability(device)
    return None if major >= 8 else f"compute capability {major}.x (ldmatrix and m16n8k16 need 8.0+)"


class Scratch(NamedTuple):
    """The parts' means and sums, and how many of them are there (0 between two launches)."""
    part: torch.Tensor
    lse: torch.Tensor
    count: torch.Tensor


def scratch(sessions: int, heads: int, kv_heads: int, slabs_a_pair: int, device) -> Scratch:
    """Room for up to ``sessions`` sessions and ``slabs_a_pair`` = sessions x parts of the widest call: a launch with fewer takes the front of it."""
    a_slab = ROWS * int(heads) // int(kv_heads) * HEADS_A_BLOCK
    slabs = int(slabs_a_pair) * int(kv_heads) // HEADS_A_BLOCK
    return Scratch(torch.empty((slabs, a_slab, HEAD_DIM // 2), dtype=torch.int32, device=device), torch.empty((slabs, a_slab), dtype=torch.float32, device=device),
                   torch.zeros((int(sessions) * int(kv_heads) // HEADS_A_BLOCK,), dtype=torch.int32, device=device))


def scratch_bytes(slabs_a_pair: int, heads: int) -> int:
    """What :func:`scratch` takes, the counters aside."""
    return int(slabs_a_pair) * ROWS * int(heads) * (HEAD_DIM * 2 + 4)


def attend(q: torch.Tensor, k_own: torch.Tensor, v_own: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, table: torch.Tensor, lines: torch.Tensor, lens: torch.Tensor, *, width: int,
           window_left: int, scale: float, parts: int, room: Scratch, causal: bool = False) -> torch.Tensor:
    """``q`` [sessions x 8, heads, 128] BF16 over the first ``lens[s]`` (up to ``width``) cells ``table[lines[s]]`` names in the pool, and over the draft rows' own ``k_own`` / ``v_own`` [sessions x 8,
    kv_heads, 128] BF16 (their rows may lie apart). ``k_pool`` / ``v_pool``: the packed int8 rows of ``srt/formhp_kvint8.py`` [slots, 1, row_bytes]. A row sees nothing further back than ``window_left``;
    slot 0 is nobody's cell."""
    out = torch.empty_like(q)
    _jit_draft_window_module(int(q.shape[1]), int(k_own.shape[1])).draft_window_attend(q, k_own, v_own, k_pool, v_pool, table, lines, lens, int(width), int(window_left), bool(causal), float(scale),
                                                                                       int(parts), room.part, room.lse, room.count, out)
    return out


def reference(q: torch.Tensor, k_own: torch.Tensor, v_own: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, table: torch.Tensor, lines: torch.Tensor, lens: torch.Tensor, *, width: int,
              window_left: int, scale: float, causal: bool = False, dtype: torch.dtype = torch.float64) -> tuple:
    """:func:`attend` written down in torch: (the output in ``dtype``, the size of what an output adds up). For checks: a session after the other. The kernel's probabilities are FP16: below 2^-14 they lose
    bits, over a window's 2^11 cells together at most 2^-14 of a head's largest value. An error is held against the sum's size and 2^7 times that."""
    from flliper.srt.formhp_kvint8 import dequantize_rows

    heads, kv = int(q.shape[1]), int(k_own.shape[1])
    g, outs, sizes = heads // kv, [], []
    for s in range(int(q.shape[0]) // ROWS):
        n = min(max(int(lens[s]), 0), int(width))
        at = table[int(lines[s]), :n].long()
        there = (at > 0) & (at < int(k_pool.shape[0]))
        at = torch.where(there, at, 0)
        k, v = (torch.cat((dequantize_rows(pool[at], kv, HEAD_DIM).to(dtype), own[s * ROWS: (s + 1) * ROWS].to(dtype))) for pool, own in ((k_pool, k_own), (v_pool, v_own)))
        row, pos = torch.arange(ROWS, device=q.device)[:, None], torch.arange(n + ROWS, device=q.device)[None]
        seen = (pos >= n + row - int(window_left)) & torch.cat((there, torch.ones(ROWS, dtype=torch.bool, device=q.device)))[None]
        if causal:
            seen &= pos <= n + row
        score = torch.einsum("rhd,chd->rhc", q[s * ROWS: (s + 1) * ROWS].to(dtype), k.repeat_interleave(g, dim=1)) * float(scale)
        p, vv = torch.softmax(score.masked_fill(~seen[:, None], float("-inf")), dim=-1), v.repeat_interleave(g, dim=1)
        outs.append(torch.einsum("rhc,chd->rhd", p, vv))
        sizes.append(torch.einsum("rhc,chd->rhd", p, vv.abs()) + 2.0 ** -7 * vv.abs().amax(dim=(0, 2))[None, :, None])
    return torch.cat(outs), torch.cat(sizes)
