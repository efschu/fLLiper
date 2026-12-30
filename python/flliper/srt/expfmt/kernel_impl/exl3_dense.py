# SPDX-License-Identifier: Apache-2.0
"""Many rows times EXL3-packed matrices: the dense layers of a pipeline's stage, on a 3080, a 5090 or a V100 and for any model whose dense part is packed (DeepSeek-V4.1, the 422B).

A matrix [k, n] stays packed on the card (``trellis`` int16 [k / 16, n / 16, 16 K], ``suh`` fp16 [k], ``svh`` fp16 [n]; k and n multiples of 128). For a call it is unpacked whole into fp16, with both of the
format's transforms and its signs folded in, and multiplied with all the rows: ExLlamaV3's own way from 144 rows on (MIT; ``modules/quant/exl3.py``). What does it is the module ``ext``: ``exllamav3_ext`` on the GeForce
cards, :mod:`exl3_sm70` on a V100, the same names on both (``reconstruct_had_slice``, ``hgemm_recon``, ``hgemm_batched``).

Two places for unpacked weights, taken at :meth:`PackedDense.open`: one matrix at a time (:attr:`one`), and one set of matrices of a shape that is wanted beside it (:attr:`set`: DeepSeek's eight ``wo_a``). A result is
fp16, or fp32 where the caller hands over such a tensor; either way the products add up in fp32 or, on a GeForce, in fp16 32 at a time (``hgemm_recon``)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch

PARTS = ("trellis", "suh", "svh")


def shape_of(trellis: torch.Tensor) -> Tuple[int, int, float]:
    """(k, n, bits a value) of a packed matrix."""
    return int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16, float(trellis.shape[2]) / 16.0


class PackedDense:
    """The packed matrices of a stage by name. ``ext`` = the card's module (:func:`flliper.srt.expfmt.kernel_impl.exl3_cuda.ext` says which)."""

    def __init__(self, device: Any, ext: Any = None):
        self.device, self._ext = torch.device(device), ext
        self.packed: Dict[str, Dict[str, torch.Tensor]] = {}
        self.one: Optional[torch.Tensor] = None
        self.set: Optional[torch.Tensor] = None

    @property
    def ext(self) -> Any:
        if self._ext is None:
            from flliper.srt.expfmt.kernel_impl import exl3_cuda

            self._ext = exl3_cuda.ext()
        return self._ext

    def put(self, name: str, tensor: torch.Tensor) -> bool:
        """A checkpoint's tensor ``<matrix>.trellis|suh|svh``; False = none of these."""
        base, _, part = name.rpartition(".")
        if part not in PARTS:
            return False
        self.packed.setdefault(base, {})[part] = tensor.to(self.device)
        return True

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for p in self.packed.values() for t in p.values())

    def places(self, together: Sequence[str] = ()) -> Tuple[int, int]:
        """Values of (the widest matrix, the matrices named ``together``)."""
        size = lambda p: int(p["trellis"].shape[0]) * int(p["trellis"].shape[1]) * 256  # noqa: E731
        return max((size(p) for n, p in self.packed.items() if n not in together), default=0), sum(size(self.packed[n]) for n in together)

    def open(self, together: Sequence[str] = ()) -> int:
        """Take the two places (``together`` = the names of one block's set); -> bytes. What stands is kept if it is large enough."""
        one, some = self.places(together)
        if self.one is None or int(self.one.numel()) < one:
            self.one = torch.empty((one,), dtype=torch.float16, device=self.device)
        if some and (self.set is None or int(self.set.numel()) < some):
            self.set = torch.empty((some,), dtype=torch.float16, device=self.device)
        return 2 * (int(self.one.numel()) + (0 if self.set is None else int(self.set.numel())))

    def close(self) -> None:
        self.one = self.set = None

    def _unpack(self, name: str, place: torch.Tensor) -> torch.Tensor:
        p = self.packed[name]
        k, n, bits = shape_of(p["trellis"])
        w = place[: k * n].view(k, n)
        self.ext.reconstruct_had_slice(w, p["trellis"], p["suh"], p["svh"], bits, False, True, 0)
        return w

    def matrix(self, name: str) -> torch.Tensor:
        """fp16 [k, n], good until the next one."""
        if self.one is None:
            self.open()
        return self._unpack(name, self.one)

    def rows(self, name: str, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x`` [T, k] times the matrix ``name`` -> ``out`` fp16 or fp32 [T, n]; None = a new one in fp16."""
        x = x.to(torch.float16).contiguous()
        w = self.matrix(name)
        y = torch.empty((int(x.shape[0]), int(w.shape[1])), dtype=torch.float16, device=x.device) if out is None else out
        if len(x):
            self.ext.hgemm_recon(x, w, y)
        return y

    #: ``V41Text``'s name for it
    lin = rows

    def unpacked(self, wide: str, groups: Tuple[str, ...], rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """``V41Text.unpacked``: (``wide`` [k, n], good until the next :meth:`rows`; the set ``groups`` [G, k, n], good until the next set)."""
        if self.set is None or self.one is None:
            self.open(groups)
        k, n, _bits = shape_of(self.packed[groups[0]]["trellis"])
        for g, name in enumerate(groups):
            self._unpack(name, self.set[g * k * n:])
        return self.matrix(wide), self.set[: len(groups) * k * n].view(len(groups), k, n)

    def product(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """``V41Text.product``: rows times a matrix of :meth:`unpacked`, [T, k] x [k, n] or a group each, [G, T, k] x [G, k, n]; fp16."""
        y = torch.empty((*x.shape[:-1], int(w.shape[-1])), dtype=torch.float16, device=x.device)
        (self.ext.hgemm_recon if w.dim() == 2 else self.ext.hgemm_batched)(x.to(torch.float16).contiguous(), w, y)
        return y
