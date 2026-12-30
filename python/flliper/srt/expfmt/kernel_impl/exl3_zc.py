"""nemochonk-422b-1223: the zero-copy assist of the EXL3 format -- a card computes experts that live in host RAM (FORMHP-ZC, formhp_zc).

A CPU row of this format IS the card's arena row (the checkpoint's bytes: trellis + sign / scale vectors), so the arena kernel (ExLlamaV3's, through
pointer tables) runs on the mapped host rows as it stands. With a ``stage`` every distinct row of a call is copied into VRAM once, in wide loads, before it is
computed: the trellis is walked tile by tile, by every SM group of the expert, and each of those reads would otherwise cross the link in 96-byte pieces."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

_BLOCKS: Dict[Tuple, Any] = {}


def _up16(n: int) -> int:
    return (int(n) + 15) // 16 * 16


def stage_item_bytes(gu_view: torch.Tensor, down_view: torch.Tensor) -> int:
    """One expert in the stage buffer: both runs behind each other (the kernel needs all of it in one launch)."""
    return _up16(gu_view[0].numel()) + _up16(down_view[0].numel())


def _block(gu: torch.Tensor, dn: torch.Tensor, geo: Tuple[int, int, int, int, str]) -> Any:
    """The arena block of VIEWS over ``gu`` / ``dn`` [n, bytes] (any row stride), built once per address: its pointer tables are baked into the graphs."""
    from flliper.srt.expfmt.kernel_impl.exl3_rows import block_from_rows

    key = (int(gu.data_ptr()), int(dn.data_ptr()), int(gu.shape[0]), int(gu.stride(0)), geo)
    b = _BLOCKS.get(key)
    if b is None:
        h, i, k13, k2, cb = geo
        b = _BLOCKS[key] = block_from_rows(gu, dn, h, i, k13, k2, cb, views=True)
    return b


def forget(*tensors: torch.Tensor) -> None:
    ptrs = {int(t.data_ptr()) for t in tensors}
    for k in [k for k in _BLOCKS if k[0] in ptrs or k[1] in ptrs]:
        del _BLOCKS[k]


def _runs(v: torch.Tensor) -> torch.Tensor:
    n, b = int(v.shape[0]), int(v.shape[1])
    return v.as_strided((n, 1, 1, b), (int(v.stride(0)), b, b, 1))


def row_moe(geo: Tuple[int, int, int, int, str], gu_view: torch.Tensor, down_view: torch.Tensor, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor,
            stage: Optional[Any] = None) -> torch.Tensor:
    """fp32 [T, H]: the lanes ``slots`` [T, K] (row of the views, -1 = not this card's) of one window. ``stage.z`` is the assist's ``z_max``: the owner plan and
    the per-window split never give a card more distinct rows a layer, so every live lane has its item."""
    from flliper.srt.expfmt.kernel_impl.exl3_arena import masked_moe

    s = slots.to(torch.int32).contiguous()
    n, lanes = int(gu_view.shape[0]), int(s.numel())
    if stage is not None:
        g4, d4 = _runs(gu_view), _runs(down_view)
        why = stage.why_not(g4, lanes, h.device) or ("" if stage_item_bytes(gu_view, down_view) <= stage.item_bytes else "an expert is larger than the stage's item")
        if why:
            stage.skipped += 1
            stage.skip_why = why
        else:
            at = _up16(gu_view.shape[1])
            stage.calls += 1
            stage.items(s, n)
            stage.stage(g4)
            stage.stage(d4, at)
            z, ib = int(stage.z), int(stage.item_bytes)
            blk = _block(stage.buf.as_strided((z, int(gu_view.shape[1])), (ib, 1), 0), stage.buf.as_strided((z, int(down_view.shape[1])), (ib, 1), at), geo)
            return masked_moe(h, blk, stage.slot2[:lanes].view(s.shape), w, out_fp32=True)
    return masked_moe(h, _block(gu_view, down_view, geo), s, w, out_fp32=True)
