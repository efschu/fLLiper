# SPDX-License-Identifier: Apache-2.0
"""formhp_swap_codec -- the ONE byte layout of a swap payload (one expert + two exact fp32 scales), for EVERY card (formhp-einecode-s5a-1110, E).

Why a leaf of its own. ``MarlinPayloadCodec`` lived in ``formhp_swap_cascade`` (the host's and the 3080's data plane); the V100 peer kept a RESTATED copy
of the same arithmetic (the former V100 payload module: ``PayloadSpec`` / ``PayloadTable`` / ``host_field_order``, and ``formhp_arena_1cat``'s
``marlin_payload_layout`` / ``marlin_payload_views``; all deleted) because its files are loaded BY PATH under ``python -I`` where the flliper package cannot be imported (the emergency start path,
test ``test_every_module_the_peer_loads_by_path_imports_no_flliper_anywhere``). A copy is a second code. This module is the shared one: stdlib + torch + numpy
only, no flliper import, so the host / the 3080 import it as a package member (``formhp_swap_cascade`` re-exports every name: ``sc.MarlinPayloadCodec`` is
this very class) and the V100 files load THE SAME FILE by path (``formhp_arena_1cat._codec_lib`` takes the host's module object first when the lean hull
already imported it).

What is here (moved verbatim out of ``formhp_swap_cascade``, nothing re-written): ``MARLIN_FIELDS``, ``block_fields``, ``MarlinPayloadCodec``
(``from_block`` / ``from_blocks`` / ``for_layer`` / ``match`` / ``of_block`` / ``split_items`` / ``describe`` / ``pack`` / ``unpack``), ``payload_views`` /
``exact_view``; new on top of it, the small helpers the V100 used to get from its copy: ``MarlinPayloadCodec.from_layer_shapes`` (a table codec from per-layer
shapes, no blocks needed: the V100 builds the layout before it has a block), ``record_views`` / ``pack_record`` (ONE payload buffer <-> fields: ``payload_views`` /
``exact_view`` / ``pack`` over a one-row view) and the payload FORMAT ID of a slot (``FORMAT_IDS``, ``FORMAT_ID_OFFSET``: ``formhp_swap_cascade._UP_FID_OFF`` is this
number, the V100 lane stamps / checks it).

The error of a refusal is the HOST's ``FormhpControlError`` where this module is a member of the flliper package (the tests and the cascade expect it) and a
``SwapCodecError`` where it is loaded by path (no package: the relative import below raises ImportError before it touches anything).
"""
from __future__ import annotations

import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

#: every field a Marlin payload CAN carry (nvfp4_expert_layouts.MARLIN_BLOCK_FIELDS order). formhp-expfmt-1030: what a payload of
#: THIS boot carries is ``formhp_swap_cascade.marlin_fields()`` (the expert format's: NVFP4 all six, INT4 g128 without gs13 / gs2) -- production
#: code iterates that; the constant stays the NVFP4 / full list the tests compare against.
MARLIN_FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2")
_ALIGN = 64
#: bytes of a slot header (job / layer / expert / valid int32 at +0, checksum 2 x int64 at +16, flag at +32, format id at +40; the payload at +64)
HDR_BYTES = 64
EXACT_BYTES = 8  # two fp32: the exact global scales of a payload; NaN, NaN for a format without them


class SwapCodecError(RuntimeError):
    """A payload that does not fit its codec, by name (field, bytes) -- where this module is loaded by path (no flliper package)."""


def _error():
    """The error class of a refusal: the host's ``FormhpControlError`` for a member of the flliper package, else :class:`SwapCodecError`."""
    try:
        from .formhp_control import FormhpControlError   # package-relative: raises ImportError for a module loaded by path

        return FormhpControlError
    except ImportError:
        return SwapCodecError


#: nemochonk-1219 (e8): 1-byte float dtypes the CUDA kernel of ``torch._foreach_copy_`` does not carry (torch 2.11, device 19.12.2026:
#: ``NotImplementedError: "foreach_tensor_copy" not implemented for 'Float8_e8m0fnu'`` -- the block-scale dtype of an MXFP4 arena;
#: the CPU path and ``Tensor.copy_`` carry it, NVFP4's ``float8_e4m3fn`` goes through the kernel and is left exactly as it was)
NO_FOREACH_DTYPES = frozenset(d for d in (getattr(torch, "float8_e8m0fnu", None),) if d is not None)


def copy_pairs(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor], non_blocking: bool = False) -> None:
    """``dsts[i].copy_(srcs[i])`` for all i in ONE torch call (one GIL hand-over; stream order as ``copy_``) -- the ONE place every
    copy of expert FIELDS (codes and block scales: swap pack / land, the cold stream's convert cache) goes through. A pair whose
    two tensors share a dtype of :data:`NO_FOREACH_DTYPES` is copied as its uint8 views: a 1-byte dtype, so the same bytes, the
    same strides, the same devices and order -- only the kernel's dtype switch sees ``uint8``. Every other pair is passed as is."""
    if not dsts:
        return
    if NO_FOREACH_DTYPES and any(d.dtype in NO_FOREACH_DTYPES for d in dsts):
        dsts, srcs = list(dsts), list(srcs)
        for i, d in enumerate(dsts):
            if d.dtype in NO_FOREACH_DTYPES and srcs[i].dtype == d.dtype:
                dsts[i], srcs[i] = d.view(torch.uint8), srcs[i].view(torch.uint8)
        torch._foreach_copy_(dsts, srcs, non_blocking=non_blocking)
        return
    torch._foreach_copy_(list(dsts), list(srcs), non_blocking=non_blocking)


def _align(n: int, a: int = _ALIGN) -> int:
    return -(-int(n) // int(a)) * int(a)


def block_fields(block: Any) -> Tuple[str, ...]:
    """formhp-expfmt-1030: the payload fields a block carries -- ``MarlinExpertBlock.fields()``, or (a duck-typed block, e.g. a
    test namespace) every field of MARLIN_FIELDS it has."""
    fn = getattr(block, "fields", None)
    if callable(fn):
        return tuple(fn())
    return tuple(f for f in MARLIN_FIELDS if getattr(block, f, None) is not None)


# ---------------------------------------------------------------------------------------------------------------
# One expert in the Marlin form <-> bytes
# ---------------------------------------------------------------------------------------------------------------
class MarlinPayloadCodec:
    """Fixed byte layout of ONE expert of a ``MarlinExpertBlock`` (fields ``[1, ...]``) + two exact fp32 scales.

    formhp-expfmt-1030: the fields are the block's own (``MarlinExpertBlock.fields()`` -- the expert format's payload: NVFP4
    w13/w2/s13/s2/gs13/gs2, INT4 g128 w13/w2/s13/s2); the two exact-scale floats stay in every layout (NaN = none, the rule
    every path already follows), so the slot shape / the engine's op count differ between formats only by the fields."""

    def __init__(self, shapes: Mapping[str, Tuple[Tuple[int, ...], torch.dtype]]):
        # formhp-generic-1031: the payload is the block's byte rows in ANY expert format -- the Marlin fields keep their
        # MARLIN_FIELDS order (NVFP4 / INT4 slots byte-identical to before), every other field (zero points, act_order
        # indices, a GGUF arena's w1 / w3 / tt ...) follows in the block's own order. No format is refused here.
        known = tuple(f for f in MARLIN_FIELDS if f in shapes)
        self.fields: Tuple[str, ...] = known + tuple(f for f in shapes if f not in known)
        if not self.fields:
            raise _error()("swap payload codec without any payload field")
        self.shapes = {f: (tuple(int(d) for d in shapes[f][0]), shapes[f][1]) for f in self.fields}
        self.offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        for f in self.fields:
            shape, dt = self.shapes[f]
            n = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
            self.offsets[f] = (off, n)
            off = _align(off + n, _ALIGN)
        self.exact_off = off
        self.nbytes = _align(off + 8, _ALIGN)
        #: formhp-generic-1031: layer -> that layer's codec when the layers' slot shapes differ (a GGUF checkpoint mixes
        #: ggml types per layer); every codec of one table shares ONE ``nbytes`` (the mailbox slot stride = the largest)
        self._by_layer: Dict[int, "MarlinPayloadCodec"] = {}
        self._plain: Tuple["MarlinPayloadCodec", ...] = ()

    @classmethod
    def from_block(cls, block: Any) -> "MarlinPayloadCodec":
        return cls({f: (tuple(getattr(block, f).shape[1:]), getattr(block, f).dtype) for f in block_fields(block)})

    @classmethod
    def from_blocks(cls, blocks: Mapping[int, Any]) -> "MarlinPayloadCodec":
        """formhp-generic-1031: ONE codec over every layer's arena block. Uniform layers (NVFP4, INT4, AWQ ...) give exactly
        ``from_block`` of the first; layers with different slot shapes (GGUF: per-layer ggml types) give a TABLE codec --
        it carries the largest layer's layout, ``for_layer(l)`` / ``of_block(b)`` / ``match(fields)`` name the plain codec of
        a layer, and every codec of the table shares the largest ``nbytes`` (the mailbox slot stride)."""
        return cls._table(sorted((int(l), cls.from_block(b)) for l, b in blocks.items()))

    @classmethod
    def from_layer_shapes(cls, by_layer: Mapping[int, Mapping[str, Tuple[Tuple[int, ...], torch.dtype]]]) -> "MarlinPayloadCodec":
        """formhp-einecode-s5a-1110: the table codec of per-layer SHAPES (``{layer: {field: (per-expert shape, dtype)}}``, the block's own field order) --
        the same table :meth:`from_blocks` builds over arena blocks, for a card that knows the layout before (or without) a Marlin block: the V100's GGUF
        payload (per-layer ggml types) and its raw formats. One group of equal layouts = the plain codec of the first layer (as ``from_blocks``)."""
        return cls._table(sorted((int(l), cls(sh)) for l, sh in by_layer.items()))

    @classmethod
    def _table(cls, items: Sequence[Tuple[int, "MarlinPayloadCodec"]]) -> "MarlinPayloadCodec":
        if not items:
            raise _error()("swap payload codec over zero layers")
        groups: Dict[Tuple, "MarlinPayloadCodec"] = {}
        by_layer: Dict[int, "MarlinPayloadCodec"] = {}
        for l, c in items:
            by_layer[l] = groups.setdefault(c.describe(), c)
        if len(groups) == 1:
            return items[0][1]
        big = max(groups.values(), key=lambda c: c.nbytes)
        for c in groups.values():
            c.nbytes = big.nbytes
        table = cls({f: big.shapes[f] for f in big.fields})
        table.nbytes = big.nbytes
        table._by_layer = by_layer
        table._plain = tuple(groups.values())
        return table

    def for_layer(self, layer: int) -> "MarlinPayloadCodec":
        """formhp-generic-1031: the plain codec of ``layer`` (itself for a uniform model)."""
        if not self._by_layer:
            return self
        c = self._by_layer.get(int(layer))
        if c is None:
            raise _error()(f"swap payload codec has no layer {layer} (layers {sorted(self._by_layer)[:4]}...)")
        return c

    def match(self, fields: Mapping[str, torch.Tensor], stacked: bool = False) -> "MarlinPayloadCodec":
        """formhp-generic-1031: the plain codec whose per-expert shapes ``fields`` has (``[1 | n, ...]``; itself when uniform)."""
        if not self._by_layer:
            return self
        for c in self._plain:
            if all(f in fields and tuple(fields[f].shape[1:]) == c.shapes[f][0] for f in c.fields):
                return c
        raise _error()("swap payload fields " + str({f: tuple(t.shape) for f, t in fields.items()})
                                 + " fit no layer codec of this table")

    def of_block(self, block: Any) -> "MarlinPayloadCodec":
        """formhp-generic-1031: the plain codec of an arena ``block`` (its per-expert shapes)."""
        if not self._by_layer:
            return self
        return self.match({f: getattr(block, f) for f in block_fields(block)})

    @property
    def layered(self) -> bool:
        return bool(self._by_layer)

    def split_items(self, items: Sequence[Tuple[Any, int, int]]) -> List[Tuple["MarlinPayloadCodec", List[Tuple[Any, int, int]]]]:
        """formhp-generic-1031: ``(block, addr, row)`` items grouped by their block's plain codec (one group when uniform)."""
        if not self._by_layer:
            return [(self, list(items))]
        out: Dict[int, Tuple["MarlinPayloadCodec", List[Tuple[Any, int, int]]]] = {}
        seen: Dict[int, "MarlinPayloadCodec"] = {}
        for it in items:
            c = seen.get(id(it[0]))
            if c is None:
                c = seen[id(it[0])] = self.of_block(it[0])
            out.setdefault(id(c), (c, []))[1].append(it)
        return list(out.values())

    def describe(self) -> Tuple:
        return tuple((f, self.shapes[f][0], str(self.shapes[f][1])) for f in self.fields)

    def pack(self, fields: Mapping[str, torch.Tensor], exact: Tuple[float, float], out: torch.Tensor) -> None:
        """formhp-swaplfu-1026: a DEVICE field is copied straight into the slot (one D2H DMA into the pinned mailbox,
        no pageable bounce + second memcpy); the slot offsets are 64 B aligned, so the slot bytes view as the field
        dtype."""
        for f in self.fields:
            a, n = self.offsets[f]
            src = fields[f].detach().reshape(-1)
            if src.dtype != self.shapes[f][1] or src.numel() * src.element_size() != n:
                raise _error()(f"swap payload field {f}: {tuple(src.shape)} {src.dtype} does not fit the "
                                         f"codec {self.shapes[f]}")
            out[a:a + n].view(src.dtype).copy_(src)
        out[self.exact_off:self.exact_off + 8].copy_(
            torch.tensor([float(exact[0]), float(exact[1])], dtype=torch.float32).view(torch.uint8))

    def unpack(self, view: torch.Tensor, copy: bool = True) -> Tuple[Dict[str, torch.Tensor], Tuple[float, float]]:
        """``copy=False`` returns VIEWS of the slot (formhp-swaplfu-1026: the mailbox slot stays untouched until the
        next job is planned, i.e. after this job's commit -- a view saves the host memcpy before the H2D)."""
        out: Dict[str, torch.Tensor] = {}
        for f in self.fields:
            a, n = self.offsets[f]
            shape, dt = self.shapes[f]
            v = view[a:a + n]
            out[f] = (v.clone() if copy else v).view(dt).reshape((1,) + shape)
        ex = view[self.exact_off:self.exact_off + 8].clone().view(torch.float32)
        return out, (float(ex[0]), float(ex[1]))


def payload_views(codec: "MarlinPayloadCodec", rows: torch.Tensor, base: int) -> Dict[str, torch.Tensor]:
    """``rows`` uint8 ``[n, stride]`` (a mailbox run or a staging buffer of the same shape), payload at column ``base``
    -> per Marlin field a VIEW ``[n, *shape]`` in the field dtype (slot offsets are 64 B aligned, the stride 4 KiB)."""
    n = int(rows.shape[0])
    out: Dict[str, torch.Tensor] = {}
    for f in codec.fields:
        a, nb = codec.offsets[f]
        shape, dt = codec.shapes[f]
        out[f] = rows[:, base + a:base + a + nb].view(dt).view((n,) + shape)
    return out


def exact_view(codec: "MarlinPayloadCodec", rows: torch.Tensor, base: int) -> torch.Tensor:
    """The two exact fp32 global scales of every slot of a run: float32 ``[n, 2]`` view."""
    return rows[:, base + codec.exact_off:base + codec.exact_off + 8].view(torch.float32)


def record_views(codec: "MarlinPayloadCodec", buf: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """ONE payload buffer (uint8, e.g. a DOWN slot after its header) -> ({field: typed VIEW of the per-expert shape}, exact fp32 ``[2]`` view): the
    3080 landing's :func:`payload_views` / :func:`exact_view` over a one-row view of the buffer, nothing else."""
    b = buf.reshape(-1)
    if b.dtype != torch.uint8 or b.numel() < codec.nbytes:
        raise _error()(f"swap payload: need uint8 >= {codec.nbytes} B, got {b.dtype} {b.numel()} B")
    rows = b[:codec.nbytes].reshape(1, -1)
    return {f: v[0] for f, v in payload_views(codec, rows, 0).items()}, exact_view(codec, rows, 0)[0]


def pack_record(codec: "MarlinPayloadCodec", fields: Mapping[str, torch.Tensor], exact: Optional[torch.Tensor] = None,
                out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fields (+ the exact fp32 pair, NaN NaN when None) -> ONE payload buffer through :meth:`MarlinPayloadCodec.pack`. A reused ``out`` has its bytes zeroed
    first (the gaps between the 64-byte aligned fields): the same bytes as a fresh buffer."""
    missing = [f for f in codec.fields if f not in fields]
    if missing:
        raise _error()(f"swap payload: field {missing[0]} missing (have {sorted(fields)})")
    dev = next(iter(fields.values())).device
    if out is None:
        out = torch.zeros(codec.nbytes, dtype=torch.uint8, device=dev)
    else:
        out.reshape(-1)[:codec.nbytes].zero_()
    nan = float("nan")
    ex = (nan, nan) if exact is None else tuple(float(x) for x in exact.reshape(2).to(torch.float32).tolist())
    codec.pack({f: fields[f] for f in codec.fields}, ex, out.reshape(-1))
    return out


# ---------------------------------------------------------------------------------------------------------------
# the payload FORMAT ID of a slot (moved here from the deleted V100 payload module)
# ---------------------------------------------------------------------------------------------------------------
#: format id of a payload slot (int32 at FORMAT_ID_OFFSET of the slot; 0 = not stamped). ``formhp_swap_cascade._UP_FID_OFF`` is FORMAT_ID_OFFSET (a test pins it).
FORMAT_IDS: Dict[str, int] = {"nvfp4": 1, "gguf": 2, "int4": 3, "fp8": 4, "mxfp4": 5, "exl3": 6}
#: inside the free bytes of the 64-byte slot header (job / layer / expert / valid at +0, checksum at +16, flag at +32): +40, 4 bytes
FORMAT_ID_OFFSET = 40
HEADER_BYTES = HDR_BYTES


def format_id(fmt: str) -> int:
    try:
        return FORMAT_IDS[str(fmt)]
    except KeyError:
        raise _error()(f"payload format {fmt!r} has no id (known: {sorted(FORMAT_IDS)})") from None


def format_of_id(code: int) -> Optional[str]:
    for k, v in FORMAT_IDS.items():
        if v == int(code):
            return k
    return None


def write_format_id(slot: torch.Tensor, fmt: str) -> None:
    """Stamp ``fmt``'s id into a slot byte view (uint8, header included: the id sits at :data:`FORMAT_ID_OFFSET`)."""
    b = slot.reshape(-1)
    if b.dtype != torch.uint8 or b.numel() < HEADER_BYTES:
        raise _error()(f"format id: need a uint8 slot view of >= {HEADER_BYTES} B, got {b.dtype} {b.numel()} B")
    b[FORMAT_ID_OFFSET:FORMAT_ID_OFFSET + 4].copy_(torch.frombuffer(bytearray(struct.pack("<i", format_id(fmt))), dtype=torch.uint8))


def read_format_id(slot: torch.Tensor) -> int:
    b = slot.reshape(-1)[FORMAT_ID_OFFSET:FORMAT_ID_OFFSET + 4].detach().cpu().numpy().tobytes()
    return struct.unpack("<i", b)[0]


def check_format_id(slot: torch.Tensor, fmt: str, where: str = "") -> None:
    """The slot's stamped id must be 0 (not stamped: the lane of today) or ``fmt``'s; another format is a named error."""
    got = read_format_id(slot)
    if got not in (0, format_id(fmt)):
        raise _error()(f"{where or 'payload'}: slot is stamped format {format_of_id(got) or got!r}, this peer computes {fmt!r}")


__all__ = ["MARLIN_FIELDS", "MarlinPayloadCodec", "SwapCodecError", "block_fields", "payload_views", "exact_view", "record_views", "pack_record",
           "FORMAT_IDS", "FORMAT_ID_OFFSET", "HEADER_BYTES", "format_id", "format_of_id", "write_format_id", "read_format_id", "check_format_id"]
