# SPDX-License-Identifier: Apache-2.0
"""An NVFP4 expert from the 5090's and the 3080s' form (Marlin) into a V100's (1Cat) and back, on the V100, in a few steps.

Both forms hold the same 4-bit codes and the same scales, only in another order, and the order repeats itself: a byte of either form carries two codes of ONE output row n, 16 inputs k of a row are eight bytes in
both, and the rest is which row lies where. So the way from one to the other is a transposition, a pick within eight bytes, a transposition; the scales a pick within 64 and a table of 256. The converters this
card has had until now (``formhp_arena_1cat``: Marlin -> checkpoint -> 1Cat and back) say the same with index tables as long as the expert, 25 MiB on the card, expert by expert through ``nvfp4_sm70_prepare``: 3 to 5 ms.

    codes     1Cat    [shard 4][block of 32 rows][40 k][8 k][32 n] 4 bytes: (k0 k2)(k4 k6)(k1 k3)(k5 k7), a shard = 160 of the expert's 640 inner rows (w13: gate rows, then up rows)
              Marlin  [16 k][block of 64 rows][n % 8][k % 8 / 2][n / 16][k % 2][n / 8 % 2]: (k, k + 8)
    scales    1Cat    the checkpoint's bytes, a shard = 160 inner rows
              Marlin  [group][n], 64 n in Marlin's order, every value moved up by its table
    global    1Cat    the checkpoint's fp32, once a shard. Marlin holds bf16: from there it is taken from the checkpoint's own table (``V100Ingest._exact_layer``), never from the rounded word

Found with 24 experts out of both form files of Qwen3.8-Flash-Next (the 1Cat file was written by the V100 itself); :func:`prove` holds it against the checkpoint on the card before anybody uses it."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch

H, I, NSH, IS = 2560, 640, 4, 160
#: the fields of the two forms (formhp_arena_1cat.V100Ingest.FORM_FIELD_ORDER; formhp_swap_codec.MARLIN_FIELDS)
ONECAT = ("w13", "w2", "c13", "c2", "g13", "g2")
MARLIN = ("w13", "w2", "s13", "s2", "gs13", "gs2")
# within eight bytes = 16 inputs of one row: which byte the low and the high code of a target byte come from, and whether they are its high half
_TO_MARLIN = ((0, 2, 0, 2, 1, 3, 1, 3), (4, 6, 4, 6, 5, 7, 5, 7), (0, 0, 1, 1, 0, 0, 1, 1))
_TO_ONECAT = ((0, 4, 1, 5, 0, 4, 1, 5), (2, 6, 3, 7, 2, 6, 3, 7), (0, 0, 0, 0, 1, 1, 1, 1))


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


class Reform:
    """The two ways, on ``dev``. Everything runs on the current stream; what it needs beside its ends are three copies of the larger code matrix (4.7 MiB) out of torch's pool (booked: formhp_card_station.REFORM_MIB)."""

    def __init__(self, dev: Any, layouts: Any = None, *, interleaved: bool = False, perm13: Any = None, perm2: Any = None):
        from flliper.srt.layers.moe.formhp_arena_1cat import load_layouts_lib

        if interleaved:
            raise ValueError("this card's gate and up rows are interleaved: another order")
        for name, p in (("w13", perm13), ("w2", perm2)):
            if p is not None and not torch.equal(p.cpu(), torch.arange(p.numel())):
                raise ValueError(f"this card's library keeps the scales of {name} in another order than the checkpoint")
        self.dev, self.nl = torch.device(dev), layouts or load_layouts_lib()
        perm = self.nl.mi._scale_perms("cpu")[0]
        if H % perm.numel() or 2 * I % perm.numel():
            raise ValueError(f"Marlin orders its scales in groups of {perm.numel()}, the expert has {2 * I} and {H} rows")
        self.G = int(perm.numel())
        pick = perm[torch.arange(self.G).view(-1, 4)[:, self.nl.mi._I4].reshape(-1)]
        up, down = self.nl._scale_luts()
        on = lambda t, d=torch.int32: torch.as_tensor(t, dtype=d).to(self.dev)      # noqa: E731
        self._codes = {k: (on(lo), on(hi), on(half, torch.uint8) * 4) for k, (lo, hi, half) in (("marlin", _TO_MARLIN), ("onecat", _TO_ONECAT))}
        self._scales = {"marlin": (on(pick), up.to(self.dev)), "onecat": (on(torch.argsort(pick)), down.to(self.dev))}

    def _swap(self, x: torch.Tensor, to: str) -> torch.Tensor:
        """``x`` [n, k / 16, 8] in one form's bytes -> in the other's."""
        lo, hi, half = self._codes[to]
        a, b = x.index_select(2, lo), x.index_select(2, hi)
        a >>= half
        a &= 15
        b >>= half
        b <<= 4
        a |= b
        return a

    def _move(self, s: torch.Tensor, to: str) -> torch.Tensor:
        pick, table = self._scales[to]
        x = s.index_select(-1, pick)
        return table.index_select(0, x.view(-1).int()).view(x.shape)

    def to_marlin(self, row: Mapping[str, torch.Tensor], rec: Mapping[str, torch.Tensor]) -> None:
        """A row of this card's arena (``row[f]`` [4, ...]) into the fields of a Marlin record."""
        x = row["w13"].reshape(-1).view(torch.int32).view(NSH, 2, 5, 64, 5, 32).permute(1, 0, 2, 5, 3, 4).reshape(2 * I, H // 16, 2)
        y = self._swap(x.view(torch.uint8), "marlin")
        _bytes(rec["w13"]).view(H // 16, 20, 8, 4, 4, 2, 2).copy_(y.view(20, 4, 2, 8, H // 16, 4, 2).permute(4, 0, 3, 5, 1, 6, 2), non_blocking=True)
        x = row["w2"].reshape(-1).view(torch.int32).view(NSH, 80, 4, 5, 32).permute(1, 4, 0, 2, 3).reshape(H, I // 16, 2)
        y = self._swap(x.view(torch.uint8), "marlin")
        _bytes(rec["w2"]).view(I // 16, 40, 8, 4, 4, 2, 2).copy_(y.view(40, 4, 2, 8, I // 16, 4, 2).permute(4, 0, 3, 5, 1, 6, 2), non_blocking=True)
        _bytes(rec["s13"]).copy_(self._move(_bytes(row["c13"]).view(NSH, H // 16, 2, IS).permute(1, 2, 0, 3).reshape(H // 16, -1, self.G), "marlin").view(-1), non_blocking=True)
        _bytes(rec["s2"]).copy_(self._move(_bytes(row["c2"]).view(I // 16, -1, self.G), "marlin").view(-1), non_blocking=True)
        for f, g in (("gs13", row["g13"].reshape(-1)[:1]), ("gs2", row["g2"].reshape(-1)[:1])):
            rec[f].view(-1).copy_(self.nl.global_scale_f32_to_marlin(g).view(-1), non_blocking=True)

    def to_onecat(self, rec: Mapping[str, torch.Tensor], row: Mapping[str, torch.Tensor], pair: torch.Tensor) -> None:
        """The fields of a Marlin record into a row of this card's arena; ``pair`` = the checkpoint's fp32 (gate and up, down)."""
        y = _bytes(rec["w13"]).view(H // 16, 20, 8, 4, 4, 2, 2).permute(1, 4, 6, 2, 0, 3, 5).reshape(2 * I, H // 16, 8)
        x = self._swap(y, "onecat").view(torch.int32)
        row["w13"].view(-1).view(NSH, 2, 5, 64, 5, 32).copy_(x.view(2, NSH, 5, 32, 64, 5).permute(1, 0, 2, 4, 5, 3), non_blocking=True)
        y = _bytes(rec["w2"]).view(I // 16, 40, 8, 4, 4, 2, 2).permute(1, 4, 6, 2, 0, 3, 5).reshape(H, I // 16, 8)
        x = self._swap(y, "onecat").view(torch.int32)
        row["w2"].view(-1).view(NSH, 80, 4, 5, 32).copy_(x.view(80, 32, NSH, 4, 5).permute(2, 0, 3, 4, 1), non_blocking=True)
        row["c13"].view(NSH, H // 16, 2, IS).copy_(self._move(_bytes(rec["s13"]).view(H // 16, -1, self.G), "onecat").view(H // 16, 2, NSH, IS).permute(2, 0, 1, 3), non_blocking=True)
        row["c2"].view(-1).copy_(self._move(_bytes(rec["s2"]).view(I // 16, -1, self.G), "onecat").view(-1), non_blocking=True)
        g = pair.reshape(2)
        row["g13"].copy_(g[:1].expand(NSH, 2), non_blocking=True)
        row["g2"].copy_(g[1:].expand(NSH, 1), non_blocking=True)

    def same_expert(self, rec: Mapping[str, torch.Tensor], pair: torch.Tensor) -> torch.Tensor:
        """bool [] on the card: the record's rounded globals are those of ``pair``, the checkpoint's for the expert it is taken for (``nvfp4_expert_layouts.exact_globals_agree``)."""
        return self.nl.exact_globals_agree(pair.reshape(1, 2), rec["gs13"].reshape(-1)[:1], rec["gs2"].reshape(-1)[:1], on_device=True).all()


def record_room(dev: Any) -> torch.Tensor:
    """Room for one expert as a Marlin record, as bytes."""
    from flliper.srt.layers.moe.formhp_arena_1cat import marlin_codec

    return torch.empty(int(marlin_codec().nbytes), dtype=torch.uint8, device=dev)


def fields_of(buf: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The Marlin fields of one record's bytes (the swap payload's places: formhp_swap_codec)."""
    from flliper.srt.layers.moe.formhp_arena_1cat import marlin_payload_views

    return marlin_payload_views(buf)[0]


def row_like(view: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """An empty row of its own, shaped like the first of ``view`` (a layer's fields, four shards an expert)."""
    return {f: torch.empty((NSH,) + tuple(view[f].shape[1:]), dtype=view[f].dtype, device=view[f].device) for f in ONECAT}


def no_scale(c: torch.Tensor) -> torch.Tensor:
    """Codes no expert's scale has on this card: zero and subnormal, a sign, NaN (``formhp_v100_experts._bad_codes``). The table of the way back does not bring them back."""
    c = c.view(torch.uint8)
    return ((c & 0x78) == 0) | ((c & 0x80) != 0) | ((c & 0x7F) == 0x7F)


def differ(got: Mapping[str, torch.Tensor], want: Mapping[str, torch.Tensor]) -> str:
    """'' or the fields that differ, with how many bytes."""
    bad = {f: int((_bytes(got[f]) != _bytes(want[f].to(got[f].device))).sum()) for f in want}
    return ", ".join(f"{f}: {n} bytes" for f, n in bad.items() if n)


def prove(ref: Reform, lib: Any, layer: int, slot: int, expert: int, record: torch.Tensor) -> str:
    """On the card, before anybody takes an expert this way: row ``slot`` of ``layer`` holds ``expert``. Its bytes in Marlin form have to be the checkpoint's (by the converters of the quantisation package, on the
    processor), and the checkpoint's in Marlin form have to become its bytes. ``record`` = room for one record. -> '' or what differs."""
    from flliper.srt.layers.moe import formhp_arena_1cat as A

    raw = type(lib).__init__.__globals__["load_layer_raw"](lib.ckpt, int(layer), [int(expert)])[int(expert)]
    want, pair = A.checkpoint_to_marlin(raw, f"layer {layer} expert {expert}")
    v, a = lib.view(int(layer)), int(slot) * NSH
    row, rec = {f: v[f][a: a + NSH] for f in ONECAT}, fields_of(record)
    ref.to_marlin(row, rec)
    why = differ(rec, want)
    if why:
        return f"layer {layer} expert {expert} out of this card's form: {why} other than the checkpoint's"
    for f in MARLIN:
        _bytes(rec[f]).copy_(_bytes(want[f]))
    back = row_like(v)
    ref.to_onecat(rec, back, pair.to(ref.dev))
    why = differ(back, row)
    if why:
        return f"layer {layer} expert {expert} into this card's form: {why} other than its row's"
    return "" if bool(ref.same_expert(rec, pair.to(ref.dev))) else f"layer {layer} expert {expert}: the record's rounded globals are not the checkpoint's"
