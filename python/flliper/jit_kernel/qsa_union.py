"""v100-1224: eight neighbouring rows of a decode round attend over the UNION of the cells they selected, each cell loaded once (after Basalt v0.10.0's qsa_prompt_union, MIT, and NInfer's block
union, Apache-2.0).

The CUDA source is ``csrc/attention/qsa_union.cuh`` (origin, adaptations and notices in its head): :func:`attend` launches a block a (tile of eight rows, K/V head, part of the union), each of which
makes its part of the union itself, and the kernel that puts a row's parts together. The rows of a tile should be one request's: rows of different requests share nothing.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 256
TILE = 8                  # rows a union is made for
STAGE = 32                # cells a block loads together (csrc: STAGE)
TABLE = 1024              # the hash table's places (csrc: BITS): with more a block does not fit a 5090
MOST_PARTS = 128
ROOM = 101376             # shared memory a block can have where the card does not say (sm_86, sm_89, sm_120)


@cache_once_per_arch
def _jit_qsa_union_module(heads: int, kv_heads: int) -> Module:
    return load_jit(
        "qsa_union", str(int(heads)), str(int(kv_heads)),
        cuda_files=["attention/qsa_union.cuh"],
        cuda_wrappers=[("qsa_union_attend", "qsa_union_attend")],
        extra_cuda_cflags=[f"-DQUN_G={int(heads) // int(kv_heads)}", f"-DQUN_KV={int(kv_heads)}"],
    )


def tiles_of(rows: int) -> int:
    return -(-int(rows) // TILE)


def least_parts(picks: int) -> int:
    """The fewest parts a union of eight rows' ``picks`` can be cut into: a part's groups fit the table even if the rows share nothing (csrc: least_parts)."""
    return -(-TILE * (int(picks) // 4 + 4) // (TABLE * 3 // 4 - 1))


def room_bytes(heads: int, kv_heads: int) -> int:
    """A block's shared memory (csrc: room_bytes(BITS)): the queries of a tile, two stages of cells with their scales, the rows' lines, the table and the list of groups."""
    stage = 2 * STAGE * HEAD_DIM + 2 * STAGE * (HEAD_DIM // 64) * 2
    return (TILE * (int(heads) // int(kv_heads)) * HEAD_DIM * 2 + 2 * stage + TILE * 8 + 8 + 15) // 16 * 16 + 2 * 8 * TABLE + 8 * (STAGE // 4)


def room_of(device: torch.device) -> int:
    """Shared memory a block of this card can have."""
    try:
        return int(getattr(torch.cuda.get_device_properties(device), "shared_memory_per_block_optin", 0) or ROOM)
    except Exception:  # noqa: BLE001 -- no properties: the smallest of the cards this is for
        return ROOM


def unfit(device: torch.device, heads: int, kv_heads: int, head_dim: int, row_bytes: int, picks: int) -> Optional[str]:
    """Why the kernels cannot serve this attention on ``device`` (None = they can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    g = int(heads) // max(1, int(kv_heads))
    if int(head_dim) != HEAD_DIM or int(kv_heads) < 1 or int(heads) % int(kv_heads) or g > 16 or g % 2:
        return f"{heads} heads over {kv_heads} of {head_dim} (an even number up to 16 of query heads a K/V head, of {HEAD_DIM})"
    if int(row_bytes) % 16 or int(row_bytes) < int(kv_heads) * (HEAD_DIM + 8):
        return f"cells of {row_bytes} bytes"
    if least_parts(picks) > MOST_PARTS:
        return f"{picks} picks a row: {TILE} rows' own groups do not fit the table"
    if room_bytes(heads, kv_heads) > room_of(device):
        return f"{heads} heads over {kv_heads}: a block needs {room_bytes(heads, kv_heads)} bytes of shared memory, this card gives {room_of(device)}"
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return f"compute capability {major}.x (cp.async needs 8.0+)"
    return None


def scratch(rows: int, heads: int, parts: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """(the parts' means, their log-sums) of ``rows`` rows: fp32 [rows x parts, heads, 256] and [rows x parts, heads]."""
    return (torch.empty((int(rows) * int(parts), int(heads), HEAD_DIM), dtype=torch.float32, device=device), torch.empty((int(rows) * int(parts), int(heads)), dtype=torch.float32, device=device))


def attend(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, row_bytes: int, kv_heads: int, picks: torch.Tensor, lens: torch.Tensor, lines: torch.Tensor, req_to_token: torch.Tensor,
           scale: float, parts: int, *, page_table: Optional[torch.Tensor] = None, door: Optional[torch.Tensor] = None, room: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
    """``q`` [n, heads, 256] bf16 over the cells ``picks`` [n, k] int32 name: positions of the row's request (``lines`` [n]: its line of ``req_to_token``), counted below ``lens`` [n]; -1 is none.
    ``page_table``: group of four rows of the pool -> page of these pools (-1: not there, masked), None = the pool's own rows. ``door``: qsa/oob_door's words, where a row outside the pool is counted.
    ``room``: :func:`scratch` for at least these rows and parts."""
    n, heads = int(q.shape[0]), int(q.shape[1])
    part, lse = room if room is not None else scratch(n, heads, parts, q.device)
    out = torch.empty_like(q)
    limit = int(page_table.shape[0]) if page_table is not None else int(k_pool.shape[0]) // 4
    _jit_qsa_union_module(heads, int(kv_heads)).qsa_union_attend(q, k_pool, v_pool, int(row_bytes), picks, lens, lines, req_to_token, page_table if page_table is not None else picks,
                                                                  page_table is not None, limit, door if door is not None else picks, door is not None, float(scale), int(parts), part, lse, out)
    return out
