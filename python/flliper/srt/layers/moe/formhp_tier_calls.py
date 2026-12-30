# SPDX-License-Identifier: Apache-2.0
"""ds41-1227 FORMHP-TIER-CALLS: the host card asks its expert kernel for all rows of a prompt window at once, not once a sub-chunk.

WHY. A window's rows go to the partner cards in sub-chunks of 2 048, and the host card had cut its own work the same way: its own experts once a sub-chunk, the streamed ones once a sub-chunk and wave. A call has
a price of its own: the kernel hands an expert (256 of its rows at the most) to a few of the card's units at a time and is over when the last one is through. Fitted over 50 passes of DeepSeek-V4.1 (starts
46 and 47, PFTIER's pairs against the cards' clocks): 2.84 ms a call of the 5090's own experts and 1.47 us a (row, expert) pair. A pass of 7 768 rows makes four of them a layer for the 13 experts of its own it
needs there, 14 ms, and twelve for the streamed ones, 24 to 30 ms. Nothing of the window waits for a sub-chunk's own part: all of it is queued before the first range gets its rows back.

WHAT. :func:`cut` puts neighbouring pieces together, ``FLLIPER_FORMHP_TIER_CALL_ROWS`` rows a call at the most (8 192; 0 = a call a sub-chunk, as before; also in the switch file, read at every window). Only
where the experts' kernel takes any number of rows in one launch: EXL3's grouped one (``exl3_cuda._grouped_wide``). The same rows, the same experts, each once; the order of a row's sum is the kernel's, as it was.

MEMORY. The kernel adds into a buffer of 4 bytes a row and channel, hands out a copy, and the window added copies of that: 14 to 16 bytes a row and channel of the call stood at once, at the very moment a pass holds
most. Starts 46 to 49: 1 846 MiB + 0.269 a row with a call a sub-chunk (30 passes), 1 345 + 0.396 with 8 192 rows a call (38), so 485 MiB more at 7 768 rows, and the pieces of a prompt came out narrower for it. So a
wide call adds where its sums belong (:func:`into`): the window's own buffer is the kernel's. A streamed expert's call holds nothing but the copy it hands out (2 bytes), one of the card's own experts 4.

Third-party projects: ExLlamaV3 (MIT) sorts a whole batch by expert before it computes (modules/block_sparse_mlp.py), the kernel is its; Basalt's prefill computes an expert once a chunk (prefill.cpp, MIT). No code taken."""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, List, Sequence, Tuple

import torch

from flliper.srt.environ import envs

ENV = "FLLIPER_FORMHP_TIER_CALL_ROWS"


def any_rows() -> bool:
    """Does the boot's expert kernel take any number of rows in one launch? (Others hold work buffers of a sub-chunk.)"""
    try:
        from flliper.srt import formhp_expert_format as _ef

        if _ef.current().name != "exl3":
            return False
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        return exl3_cuda.grouped_on() and exl3_cuda.wide_on()
    except Exception:  # noqa: BLE001 -- no boot format (a bare test)
        return False


def on_tiles() -> bool:
    """Do the boot's experts go through the kernel that takes any number of rows and leaves its sums where the window has them (:func:`straight`, :func:`own`), on this card and now?"""
    try:
        from flliper.srt import formhp_expert_format as _ef

        if _ef.current().name != "gguf":
            return False
        from flliper.srt.expfmt.kernel_impl import gguf_tiles

        return gguf_tiles.serves()
    except Exception:  # noqa: BLE001 -- no boot format (a bare test)
        return False


def rows_a_call(sub: int) -> int:
    """The rows one call of the host card's expert kernel takes in a prompt window, ``sub`` = a sub-chunk's."""
    most = int(envs.FLLIPER_FORMHP_TIER_CALL_ROWS.get())
    return max(int(sub), most) if most > int(sub) and (any_rows() or on_tiles()) else int(sub)


def cut(bounds: Sequence[Tuple[int, int]], most: int) -> List[Tuple[int, int]]:
    """``(first row, rows)`` of neighbouring pieces put together as long as no more than ``most`` rows make one. A piece is never cut."""
    out: List[Tuple[int, int]] = []
    for s, c in bounds:
        if out and out[-1][0] + out[-1][1] == s and out[-1][1] + c <= most:
            out[-1] = (out[-1][0], out[-1][1] + c)
        else:
            out.append((int(s), int(c)))
    return out


def pieces(T: int, sub: int) -> List[Tuple[int, int]]:
    """The calls over ``T`` rows."""
    most = rows_a_call(sub)
    return cut([(s, min(int(sub), int(T) - s)) for s in range(0, int(T), int(sub))], most)


class _Sums(torch.Tensor):
    """Rows of the window's sums, lent to the kernel as its buffer. It zeroes the buffer it is about to add into: here that is only the word that it took this one, what stands in it stays."""

    def zero_(self) -> "_Sums":  # type: ignore[override]
        _ZEROED[0] += 1
        return self


#: how often a kernel zeroed (:class:`_Sums`) a buffer that was lent for adding
_ZEROED = [0]


def wide(out: torch.Tensor, rows: int, sub: int) -> bool:
    """Is a call of ``rows`` rows a wide one whose sums can lie in the window's ``out``? On a card only, and not while a graph is recorded: what a graph writes to stays for good."""
    return int(rows) > int(sub) and out.is_cuda and not torch.cuda.is_current_stream_capturing() and any_rows()


def adds_there(arena: Any, out: torch.Tensor, rows: int, sub: int) -> bool:
    """May it add to what stands in ``out``? The grouped kernel does, and it reads one codebook; the other one writes its rows anew."""
    if not wide(out, rows, sub):
        return False
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as xc

    return bool(xc._CB.get(str(getattr(arena, "codebook", "")), (False, False))[1])


def straight(arena: Any, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> bool:
    """The lookups of ``arena``'s experts added into the window's ``out`` by a kernel that does so of itself, all rows in one call; False = there is none for this arena on this card, and nothing was done. One so far: the GGUF
    experts' on fp16 tensor cores (``expfmt/kernel_impl/gguf_tiles``). No sub-chunk's sums stand beside ``out``, and none are rounded to the rows' bf16 on their way."""
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    return isinstance(arena, ga.GgufArenaBlock) and ga.add_into(arena, h, slots, weights, out)


def own(experts: Any, layer: int, h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> bool:
    """:func:`straight` for the card's own experts of a layer (``experts`` = the window's kernel over its arenas), whose sums are what stands in ``out`` then: no buffer of the call's rows beside the window's."""
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    arena = (getattr(getattr(experts, "arenas", None), "blocks", None) or {}).get(layer)
    return isinstance(arena, ga.GgufArenaBlock) and ga.add_into(arena, h, slots, weights, out, anew=True)


@contextlib.contextmanager
def into(rows: torch.Tensor, add: bool = False) -> Iterator[None]:
    """The next call of the kernel sums into ``rows`` (fp32 [rows, hidden], the window's own) instead of a buffer of its own: they are its sums then; with ``add`` they are added to what stood there. What the call
    returns is a copy as ever."""
    from flliper.srt import formhp_model_geometry as _geo
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as xc

    at, hidden = str(rows.device), int(rows.shape[1])
    keys = [k for k in xc._SCRATCH if k[:2] == (at, hidden)] or [(at, hidden, int(_geo.boot_geometry().moe_intermediate))]        # (``exl3_cuda._scratch`` looks for a wide buffer under these)
    lists = [xc._WIDE_OUT.setdefault(k, []) for k in keys]
    mine, before = rows.as_subclass(_Sums) if add else rows, _ZEROED[0]
    for kept in lists:
        kept.insert(0, mine)
    try:
        yield
        if add and _ZEROED[0] == before:
            raise RuntimeError("FORMHP-TIER-CALLS: the expert kernel did not add into the window's sums")       # (a cold stream's failure: its share is computed anew, by name)
    finally:
        for kept in lists:
            kept[:] = [o for o in kept if o is not mine]
