# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: what wide pieces and the pipeline over all cards have to know of the format this start's routed experts have: the fields of a card's row, how rows that have come are read as a block of experts, the kernel, and
where an expert's bytes stand in his files. ``exl3`` (six fields, ExLlamaV3's joint unpacking) and ``gguf`` (gate and up behind one another, and down: ggml rows; ``gguf_unpack``).

Of one size and one kind have to be the experts a prompt's pieces run through (:func:`as_block`, ``formhp_pd_store._row_bytes``): the cards' rings, their places for each other's experts and the files' addresses count in rows.
The layers behind them may have others -- DeepSeek-V4.1's GGUF set has IQ1_S in blocks 0 to 19, and up to 8.7 MiB an expert above --: their rows make room for a prompt, and who lives there waits in places of the largest
size (``formhp_pd_room``); but an expert of the lower blocks moves for a prompt only into rows of his own size (``formhp_pd_place``)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

EXL3_ROW = ("w13", "su13", "sv13", "w2", "su2", "sv2")
GGUF_ROW = ("w13", "w2")


def gguf() -> bool:
    """Has somebody said yet that the experts are GGUF's? (Nobody has: EXL3's, as ever.)"""
    from flliper.srt.expfmt.entry import told

    fmt = told()
    return fmt is not None and fmt.name == "gguf"


def row() -> Tuple[str, ...]:
    """The fields of an expert's row on a card, in the order they have where they lie back to back: as in a row in RAM the gate / up half and then the down half, without what a row in RAM is filled up with."""
    return GGUF_ROW if gguf() else EXL3_ROW


def no_kernel(device: Any = None) -> Optional[str]:
    """Why wide pieces compute none of this start's experts; None = no objection from here, or nobody has said yet what they are."""
    if not gguf():
        return None
    from flliper.srt.expfmt.kernel_impl import gguf_unpack as U
    from flliper.srt.formhp_pd_gguf import on

    if not on():
        return "wide pieces of GGUF experts are switched off here"
    try:
        U._library(torch.device("cuda", torch.cuda.current_device()) if device is None and torch.cuda.is_available() else torch.device(device or "cpu"))
    except Exception as exc:  # noqa: BLE001 -- no launches here: the prompt goes the way it goes without wide pieces
        return f"this card cannot unpack GGUF experts ({type(exc).__name__}: {str(exc)[:200]})"
    return None


def kinds(blocks: Sequence[int]) -> Any:
    """What the experts of ``blocks`` are, the same for all of them: the ggml types (gate, up, down), or EXL3's ((hidden, inter, k13, k2), codebook)."""
    from flliper.srt.formhp_pd_supply import MARK

    if gguf():
        from flliper.srt.expfmt.formats import gguf as F

        types = {tuple(int(t) for t in F._types_of(int(b))) for b in blocks}
        if len(types) != 1:
            raise RuntimeError(f"{MARK}: the experts of blocks {list(blocks)} have {len(types)} different kinds of ggml rows")
        return types.pop()
    from flliper.srt.expfmt.formats import exl3 as X

    bits = {tuple(X.layer_bits(b)) for b in blocks}
    if len(bits) != 1:
        raise RuntimeError(f"{MARK}: the experts of blocks {list(blocks)} have different bit rates")
    return (*X.cpu_geometry(), *bits.pop()), X.boot_codebook()


def may_move() -> bool:
    """Has any layer behind those the pieces run through rows of an expert's own size? Without one nobody moves for a prompt (``formhp_pd_place``), and no plan counts on it. (EXL3's experts are alike in all layers.)"""
    if not gguf():
        return True
    from flliper.srt.expfmt.formats import gguf as F

    kinds_ = [t for _l, t in sorted(F.boot_types().items())]
    behind = next((i for i, t in enumerate(kinds_) if t != kinds_[0]), len(kinds_))
    return behind == len(kinds_) or kinds_[0] in kinds_[behind:]


def as_block(blocks: Sequence[int]) -> Callable[[torch.Tensor, torch.Tensor], Any]:
    """``(gu, down)`` uint8 [rows, bytes of the half], rows of ``blocks`` as they lie in RAM -> the block of experts a kernel reads, views of them."""
    kind = kinds(blocks)
    if gguf():
        from flliper.srt.expfmt.formats import gguf as F

        halves = F._GgufOps.cpu_row_shapes(int(blocks[0]))
        return lambda gu, down: F._cold_identity(*(t.reshape(int(t.shape[0]), *s) for t, s in zip((gu, down), halves)), types=kind)
    from flliper.srt.expfmt.kernel_impl import exl3_rows as R

    geometry, codebook = kind
    return lambda gu, down: R.block_from_rows(gu, down, *geometry, codebook, views=True)


def arena(layer: int, field: Callable[[str], torch.Tensor], codebook: Optional[str] = None) -> Any:
    """A card's own experts of ``layer`` as such a block; ``field(name)`` = the arena's tensor of that field, [rows, ...]."""
    if gguf():
        from flliper.srt.expfmt.formats import gguf as F

        return F._cold_identity(field("w13"), field("w2"), types=F._types_of(int(layer)))
    from flliper.srt.expfmt.formats import exl3 as X
    from flliper.srt.expfmt.kernel_impl.exl3_arena import FIELDS, Exl3ArenaBlock

    return Exl3ArenaBlock(codebook=codebook or X.boot_codebook(), **{f: field(f) for f in FIELDS})


def kernel(device: Any, hidden: int, inter: int, *shards: int) -> Any:
    """The experts' kernel of a supply (``formhp_pd_exl3.Together``) for this format; ``shards`` = the matrices of its first product, where that is not two."""
    if gguf():
        from flliper.srt.formhp_pd_gguf import Together
    else:
        from flliper.srt.formhp_pd_exl3 import Together
    return Together(device, hidden, inter, *shards)


def sizes_of(block: Any) -> Tuple[int, int]:
    """(hidden, the experts' inner width) of a block of experts."""
    t = block.w2
    if hasattr(block, "t2"):                                 # (ggml rows: ``w13`` [places, twice the inner width, bytes of a row], ``w2`` [places, hidden, bytes])
        return int(t.shape[1]), int(block.w13.shape[1]) // 2
    return int(t.shape[2]) * 16, int(t.shape[1]) * 16        # (the trellis: [slots, in / 16, out / 16, words])


# ---- where an expert's bytes stand in his files --------------------------------------------------------------------------------------------------------------
class Files:
    """(path, offset, bytes, field of the row, offset in the field) of every run of an expert. The headers are read once, an EXL3 checkpoint's for all layers."""

    def __init__(self, ckpt: str):
        self.ckpt, self.index, self.known, self.first, self.set = str(ckpt), {}, set(), ("up",), None

    def want(self, layers: Sequence[int]) -> None:
        new = sorted({int(l) for l in layers} - self.known)
        if not new:
            return
        if gguf():
            from flliper.srt.expfmt.loaders.gguf import open_checkpoint

            self.set = self.set or open_checkpoint(self.ckpt)
            self.index.update({(l, p): self.set.run_of(l, p) for l in new for p in ("gate", "up", "down")})
        else:
            from flliper.srt.model_loader import exl3_dense as xd

            # (of all layers: the headers of one would cost half as much, each time, exl3_dense.expert_tensor_index)
            for (l, e, proj, part), where in xd.expert_tensor_index(self.ckpt).items():
                self.index.setdefault((l, e), {})[(proj, part)] = where
                if proj == "gate":
                    self.first = ("gate", "up")
            self.known.update(l for l, _e in self.index)
        self.known.update(new)

    def runs(self, layer: int, expert: int) -> Optional[List[Tuple[str, int, int, str, int]]]:
        """None = he is not in these files."""
        out: List[Tuple[str, int, int, str, int]] = []
        if self.set is not None:
            if (int(layer), "down") not in self.index or not 0 <= int(expert) < int(self.set.num_experts):
                return None
            end: Dict[str, int] = {}
            for p, field in (("gate", "w13"), ("up", "w13"), ("down", "w2")):
                path, first, step, n = self.index[(int(layer), p)]
                out.append((path, first + int(expert) * step, n, field, end.get(field, 0)))
                end[field] = end.get(field, 0) + n
            return out
        have: Optional[Mapping[Tuple[str, str], Tuple[str, int, int]]] = self.index.get((int(layer), int(expert)))
        if have is None:
            return None
        for part, one, two in (("trellis", "w13", "w2"), ("suh", "su13", "su2"), ("svh", "sv13", "sv2")):
            for field, projs in ((one, self.first), (two, ("down",))):
                at = 0
                for proj in projs:
                    path, off, n = have[(proj, part)]
                    out.append((path, off, n, field, at))
                    at += n
        return out
