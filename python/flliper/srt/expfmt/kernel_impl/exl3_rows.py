# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (2): the CPU-tier ROWS of the expert format ``exl3`` -- the arena's bytes as two flat byte runs.

The CPU tier, its store, the cold ring and the swap mover carry one expert as two byte arrays (``gu``, ``down``; the duck type of
``ExpertGGML``). For EXL3 they are the arena's six fields back to back, nothing converted:

    gu    uint8 [ w13 (gate trellis, up trellis) | su13 (gate, up) | sv13 (gate, up) | zero pad ]
    down  uint8 [ w2 | su2 | sv2 | zero pad ]

(the pad makes a run a whole number of the tier engine's rows -- ``row_bytes``; the fields' bytes and offsets are the arena's)

so a row <-> arena move is byte copies at fixed offsets (``ExpertFormat.layout_identity``) and a kernel that walks the arena through
pointer tables walks a mapped row the same way.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.kernel_impl import exl3_arena as xa

__all__ = ["Exl3CpuRows", "row_layout", "row_bytes", "field_bytes", "rows_from_projections", "projections_from_rows", "rows_from_block", "fields_of_rows",
           "block_from_rows"]

#: which row holds which field, in byte order
GU_FIELDS = ("w13", "su13", "sv13")
DOWN_FIELDS = ("w2", "su2", "sv2")


def row_layout(hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> Dict[str, Tuple[str, int, int]]:
    """{field: (row 'gu' | 'down', byte offset in the row, bytes)} of one expert. A fresh dict of a remembered answer (nemochonk-422b-1224: asked for every expert that moves)."""
    return dict(_row_layout(int(hidden), int(inter), codec.as_rate(k13), codec.as_rate(k2), xa.boot_shards() if shards is None else int(shards)))


@functools.lru_cache(maxsize=256)
def _row_layout(hidden: int, inter: int, k13: int, k2: int, shards: int) -> Dict[str, Tuple[str, int, int]]:
    shapes = xa.field_shapes(hidden, inter, k13, k2, shards)
    out: Dict[str, Tuple[str, int, int]] = {}
    for row, names in (("gu", GU_FIELDS), ("down", DOWN_FIELDS)):
        off = 0
        for n in names:
            shape, dtype = shapes[n]
            nb = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
            out[n] = (row, off, nb)
            off += nb
    return out


def field_bytes(hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> Tuple[int, int]:
    """(bytes of the ``gu`` fields, bytes of the ``down`` fields) -- without the runs' padding."""
    lay = row_layout(hidden, inter, k13, k2, shards)
    return sum(lay[n][2] for n in GU_FIELDS), sum(lay[n][2] for n in DOWN_FIELDS)


def row_bytes(hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> Tuple[int, int]:
    """(bytes of ``gu``, bytes of ``down``): the fields back to back, each run zero-padded to a whole number of the tier engine's rows
    (``gu`` shards x inter rows -- 2 gated, 1 for a one-matrix kind --, ``down`` hidden rows) -- the engine sizes and copies a run as rows x row bytes (kernel_impl/exl3_cpu.py;
    2560 -> 640: ``gu`` needs no pad, ``down`` 1280 B)."""
    gb, db = field_bytes(hidden, inter, k13, k2, shards)
    rg, rd = (xa.boot_shards() if shards is None else int(shards)) * int(inter), int(hidden)
    return (gb + rg - 1) // rg * rg, (db + rd - 1) // rd * rd


@dataclass
class Exl3CpuRows:
    """One EXL3 expert in the CPU tier's row form (module doc); ``sg / su / sd`` = 1.0 (the scales live in the rows)."""

    gu: torch.Tensor
    down: torch.Tensor
    k13: int
    k2: int
    n_embd: int
    n_ff: int
    codebook: str = "mul1"
    sg: float = 1.0
    su: float = 1.0
    sd: float = 1.0

    @property
    def shards(self) -> int:
        """Matrices in the first GEMM, read off the run's size (2 = gate, up; 1 = up alone)."""
        n = int(self.gu.numel()) * int(self.gu.element_size())
        for g in (2, 1):
            if n == row_bytes(self.n_embd, self.n_ff, self.k13, self.k2, g)[0]:
                return g
        raise xa.Exl3ArenaError(f"EXL3 rows: a first run of {n} B is no expert {self.n_embd} -> {self.n_ff} at K {self.k13}")

    def nbytes(self) -> int:
        return int(self.gu.numel() + self.down.numel())

    @property
    def key(self) -> Tuple[int, int, int, int]:
        """The group key of the swap mover: rows of one key have one geometry."""
        return (codec.as_rate(self.k13), codec.as_rate(self.k2), int(self.n_embd), int(self.n_ff))

    @property
    def fmt_word(self) -> int:
        """The tier engine's format word of these rows (formhp_nvfp4_avx2.cpp fmt_ext; kernel_impl/exl3_cpu.py)."""
        from flliper.srt.expfmt.kernel_impl import exl3_cpu

        return exl3_cpu.fmt_word(self.k13, self.k2, self.codebook, self.shards)

    def with_buffers(self, gu: torch.Tensor, down: torch.Tensor) -> "Exl3CpuRows":
        """A placed copy over new buffers (same format, same geometry) -- the tier's ``rebind_rows``."""
        return Exl3CpuRows(gu, down, self.k13, self.k2, self.n_embd, self.n_ff, self.codebook, self.sg, self.su, self.sd)


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def fields_of_rows(gu: torch.Tensor, down: torch.Tensor, hidden: int, inter: int, k13: int, k2: int, views: bool = False) -> Dict[str, torch.Tensor]:
    """The six fields of STACKED rows (``gu`` uint8 [n, bytes], ``down`` uint8 [n, bytes]) as copies in the fields' dtypes and shapes
    ([n, ...]) on the rows' device. ``views`` = strided views of the rows instead (every kernel takes a slot by address and slot stride): no byte twice,
    the fields live and die with the rows -- for a caller whose rows are not written again while the block is in use."""
    n = int(gu.shape[0])
    # the kind is read off the run's size (rows of another shape than either kind's are refused below, by the boot's)
    shards = next((g for g in (2, 1) if gu.dim() == 2 and int(gu.shape[1]) == row_bytes(hidden, inter, k13, k2, g)[0]), None)
    lay = row_layout(hidden, inter, k13, k2, shards)
    shapes = xa.field_shapes(hidden, inter, k13, k2, shards)
    gb, db = row_bytes(hidden, inter, k13, k2, shards)
    if gu.dtype != torch.uint8 or down.dtype != torch.uint8 or tuple(gu.shape) != (n, gb) or tuple(down.shape) != (n, db):
        raise xa.Exl3ArenaError(f"EXL3 rows {gu.dtype} {tuple(gu.shape)} / {down.dtype} {tuple(down.shape)} do not match "
                                f"{hidden} -> {inter} at K {k13} / {k2} (gu {gb} B, down {db} B)")
    out = {}
    for name in xa.FIELDS:
        row, off, nb = lay[name]
        src = gu if row == "gu" else down
        shape, dtype = shapes[name]
        cut = src[:, off:off + nb]
        # (clone, not ``contiguous()``: the bytes of a single row are one run already, and the caller writes over them)
        out[name] = cut.view(dtype).view((n,) + shape) if views else cut.clone(memory_format=torch.contiguous_format).view(dtype).reshape((n,) + shape)
    return out


def block_from_rows(gu: torch.Tensor, down: torch.Tensor, hidden: int, inter: int, k13: int, k2: int, codebook: str, views: bool = False) -> xa.Exl3ArenaBlock:
    return xa.Exl3ArenaBlock(codebook=xa.codebook_name(codebook), **fields_of_rows(gu, down, hidden, inter, k13, k2, views))


def rows_from_block(block: xa.Exl3ArenaBlock, ids=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stacked ``(gu, down)`` rows of the block's slots (``ids`` = a subset, in that order) on the block's device -- copies."""
    def sel(t: torch.Tensor) -> torch.Tensor:
        if ids is not None:
            t = t.index_select(0, torch.as_tensor([int(x) for x in ids], device=t.device, dtype=torch.long))
        t = t.contiguous()
        return t.reshape(int(t.shape[0]), -1).view(torch.uint8)

    gb, db = row_bytes(block.hidden, block.inter, block.k13, block.k2, block.shards)

    def run(names, total: int) -> torch.Tensor:
        parts = [sel(getattr(block, n)) for n in names]
        pad = int(total) - sum(int(t.shape[1]) for t in parts)
        if pad:
            parts.append(torch.zeros((int(parts[0].shape[0]), pad), dtype=torch.uint8, device=parts[0].device))
        return torch.cat(parts, dim=1).contiguous()

    return run(GU_FIELDS, gb), run(DOWN_FIELDS, db)


def rows_from_projections(gate, up, down) -> Exl3CpuRows:
    """One expert's canonical projections -> its CPU rows (the same bytes)."""
    blk = xa.block_from_projections([(gate, up, down)])
    gu, dn = rows_from_block(blk)
    return Exl3CpuRows(gu[0].contiguous(), dn[0].contiguous(), blk.k13, blk.k2, blk.hidden, blk.inter, blk.codebook)


def projections_from_rows(e: Exl3CpuRows):
    """The inverse: (gate, up, down) canonical projections of one expert's rows."""
    blk = block_from_rows(_as_bytes(e.gu).reshape(1, -1), _as_bytes(e.down).reshape(1, -1), e.n_embd, e.n_ff, e.k13, e.k2, e.codebook)
    return xa.slot_projections(blk, 0)


def row_objects(gu: torch.Tensor, down: torch.Tensor, hidden: int, inter: int, k13: int, k2: int, codebook: str) -> List[Exl3CpuRows]:
    return [Exl3CpuRows(gu[b].contiguous(), down[b].contiguous(), codec.as_rate(k13), codec.as_rate(k2), int(hidden), int(inter), codebook)
            for b in range(int(gu.shape[0]))]
