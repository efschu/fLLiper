# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the GGUF entry of the expert-format layer ("gguf", arena kind "gguf-block").


What GGUF is to Form B: the routed experts stay in the checkpoint's ggml blocks in EVERY stage -- checkpoint (loaders/gguf.py:
sliced bytes of ``blk.N.ffn_*_exps``), GPU arena (kernel_impl/gguf_arena.py: raw rows, llama.cpp CUDA mmvq / mmq, q8_1
activations), swap codec (the arena's own fields ``w13, w2``), cold ring (identity: the CPU rows ARE arena rows), CPU tier
(kernel_impl/gguf_cpu.py: ggml-cpu's quantize_row_q8_* + vec_dot, vendored), CPU store (the same rows, layout key below), plan /
ledger bytes (exact per layer from the ggml block table; ``layer=None`` = the largest layer = the slot size). The ggml type is
chosen per layer AND per projection by the checkpoint; it rides on every projection (``Projection.extra``), every CPU row and
every arena block. Nothing is converted, nothing is requantised; a stage without a kernel for a type refuses by name.

Switches: ``FLLIPER_FORMHP_GGUF`` = 1 (default) | 0 (kill switch: GGUF checkpoints are not recognised, the boot refuses them by
name); ``FLLIPER_FORMHP_GGUF_ARITH`` = llama (default) | a16 (measurement: exact fp32 weights, no activation quantisation);
``FLLIPER_FORMHP_GGUF_CPU_ROUND`` = 32 (default: the CPU tier rounds the activations as the cards do) | 256 (as ggml-cpu).

Fremdprojekte: llama.cpp / ggml + gguf-py (MIT): block table, reference to_float, quantize / vec_dot (CPU, vendored), CUDA
mmvq / mmq (via sgl-kernel, vendored), header reader; PR #36122 IQ MMQ (G6, this tree); Form A's GGUF loaders (G1/G4, this tree).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import ExpertFormat, ExpertFormatOps, register_format
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.record import Projection
from flliper.srt.expfmt.registry import KernelEntry, LoadAdapter, register_adapter, register_kernel, register_refusal

__all__ = ["GGUF", "ARENA_GGUF", "DESCRIPTOR", "boot_types", "set_boot_checkpoint", "layer_bytes", "GgufLoadAdapter",
           "slot_layout_of", "split_gate_up"]

ARENA_GGUF = "gguf-block"
#: the family descriptor of the entry (the per-layer / per-projection type comes from the checkpoint: layer_descriptor)
DESCRIPTOR = FormatDescriptor("k-quant", 4, 256, "float16", "gguf-block", second_scale="superblock", gguf_type="MIXED")

#: the boot's checkpoint (every process detects the same directory): model dir + {layer: (gate, up, down) ggml type}
_BOOT: Dict[str, Any] = {"model_dir": None, "types": {}, "geometry": None}
#: (:func:`_largest_slot`)
_LARGEST: Dict[Tuple[Any, ...], int] = {}


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_GGUF", "1")).strip().lower() not in ("0", "off", "false", "no")


def set_boot_checkpoint(model_dir: Optional[str]) -> None:
    """Read the type table of ``model_dir`` (header only) as THIS process's GGUF checkpoint; None clears it (tests)."""
    if not model_dir:
        _BOOT.update(model_dir=None, types={}, geometry=None)
        return
    from flliper.srt.expfmt.loaders.gguf import open_checkpoint

    ck = open_checkpoint(model_dir)
    _BOOT.update(model_dir=model_dir, types=ck.type_table(), geometry=ck.geometry())


def boot_types() -> Dict[int, Tuple[int, int, int]]:
    return dict(_BOOT["types"])


def _types_of(layer: Optional[int]) -> Tuple[int, int, int]:
    tt = _BOOT["types"]
    if not tt:
        raise ExpertFormatError("GGUF expert format without a checkpoint type table (set_boot_checkpoint / detect first)")
    if layer is None:
        raise ExpertFormatError("GGUF: a per-layer question needs the layer")
    try:
        return tt[int(layer)]
    except KeyError:
        raise ExpertFormatError(f"GGUF checkpoint has no expert layer {layer}") from None


def layer_bytes(hidden: int, inter: int, layer: Optional[int] = None) -> int:
    """Bytes of ONE expert of ``layer`` (gate + up + down blocks); ``layer`` None = the largest layer (the slot size)."""
    if layer is None:
        if not _BOOT["types"]:
            raise ExpertFormatError("GGUF expert format without a checkpoint type table")
        return max(layer_bytes(hidden, inter, l) for l in _BOOT["types"])
    tg, tu, td = _types_of(layer)
    return int(inter) * (gt.row_bytes(tg, hidden) + gt.row_bytes(tu, hidden)) + int(hidden) * gt.row_bytes(td, inter)


def slot_layout_of(layer: int, hidden: int, inter: int):
    """({field: byte offset}, stride) of ONE expert slot of ``layer`` laid out flat (registry.slot_layout): w13 (or w1, w3) then
    w2, each offset and the stride a multiple of the lcm of the parts' ggml block sizes."""
    from flliper.srt.expfmt.registry import slot_layout

    tg, tu, td = _types_of(layer)
    bg, bu, bd = (gt.ggml_type(t).block_bytes for t in (tg, tu, td))
    gg, gu_, gd = _guards(tg, tu, td, hidden, inter)
    if split_gate_up():
        parts = [("w1", (inter + gg) * gt.row_bytes(tg, hidden), bg), ("w3", (inter + gu_) * gt.row_bytes(tu, hidden), bu)]
    else:
        parts = [("w13", (2 * inter + gg) * gt.row_bytes(tg, hidden), bg)]
    parts.append(("w2", (hidden + gd) * gt.row_bytes(td, inter), bd))
    return slot_layout(parts)


def _guards(tg: int, tu: int, td: int, hidden: int, inter: int) -> Tuple[int, int, int]:
    """formhp-ggufpad-1031: guard rows behind one slot of (gate | w13, up, down) -- ``gguf_arena.guard_rows`` of the field's type and K
    (H for gate / up, I for down); 0 with ``FLLIPER_FORMHP_GGUF_ROW_PAD=0`` or a K the llama.cpp MMQ step does not read past."""
    from flliper.srt.expfmt.kernel_impl.gguf_arena import guard_rows

    return guard_rows(tg, hidden), guard_rows(tu, hidden), guard_rows(td, inter)


def guard_bytes(layer: int, hidden: int, inter: int) -> int:
    """formhp-ggufpad-1031: bytes ONE expert slot of ``layer`` carries beyond its checkpoint rows (the zeroed guard rows of its fields) --
    an arena / ring / mapped-row layout property; the store and the swap payloads stay checkpoint bytes."""
    tg, tu, td = _types_of(layer)
    gg, gu_, gd = _guards(tg, tu, td, hidden, inter)
    if tg != tu or split_gate_up():
        return gg * gt.row_bytes(tg, hidden) + gu_ * gt.row_bytes(tu, hidden) + gd * gt.row_bytes(td, inter)
    return gg * gt.row_bytes(tg, hidden) + gd * gt.row_bytes(td, inter)


def slot_guard_rows_for(role: str, row_shape: Tuple[int, ...]) -> int:
    """formhp-ggufpad-1031: guard rows a slot of field ``role`` with rows of ``row_shape`` ([rows, row_bytes]) needs -- the most any boot
    layer whose field has that shape needs (``gguf_arena.guard_rows`` of its type and K); 0 for a 3-d / flat shape or no table."""
    if len(row_shape) != 2 or not _BOOT["types"] or not _BOOT["geometry"]:
        return 0
    from flliper.srt.expfmt.kernel_impl.gguf_arena import guard_rows

    h, i = _BOOT["geometry"]
    rows, rb = int(row_shape[0]), int(row_shape[1])
    best = 0
    for tg, tu, td in set(_BOOT["types"].values()):
        if role in ("w2", "down"):
            cand = ((td, i, h),)
        elif role in ("w13", "gu"):
            cand = ((tg, h, 2 * i),) if tg == tu else ()
        elif role in ("w1", "gate"):
            cand = ((tg, h, i),)
        elif role in ("w3", "up"):
            cand = ((tu, h, i),)
        else:
            cand = ()
        for t, cols, nrows in cand:
            try:
                if nrows == rows and gt.row_bytes(t, cols) == rb:
                    best = max(best, guard_rows(t, cols))
            except Exception:  # noqa: BLE001 -- a type / K without geometry: no guard from it
                continue
    return best


#: bytes of a slot's types row (GgufArenaBlock.tt, int32 [3])
TT_BYTES = 3 * 4


def arena_rows(layer: int, hidden: int, inter: int) -> Dict[str, Tuple[Tuple[int, int], torch.dtype]]:
    """{field: (shape of one slot, dtype)} of the big fields of a GgufArenaBlock of ``layer``, the guard rows behind a slot with them (:func:`guard_bytes`); the types row ``tt`` is not one of them."""
    tg, tu, td = _types_of(layer)
    if tg != tu or split_gate_up():
        raise ExpertFormatError(f"GGUF layer {layer}: gate and up of different types have no field in common")
    gg, _gu, gd = _guards(tg, tu, td, hidden, inter)
    return {"w13": ((2 * int(inter) + gg, gt.row_bytes(tg, hidden)), torch.uint8), "w2": ((int(hidden) + gd, gt.row_bytes(td, inter)), torch.uint8)}


def gguf_arena_slot_bytes(layer: int, hidden: int, inter: int) -> int:
    """Bytes of ONE expert slot of ``layer`` in a GgufArenaBlock: gate + up rows, down rows, the types row -- plus, formhp-ggufpad-1031,
    the zeroed guard rows the arena lays behind a slot whose K the llama.cpp MMQ step reads past (:func:`guard_bytes`)."""
    tg, tu, td = _types_of(layer)
    return (int(inter) * (gt.row_bytes(tg, hidden) + gt.row_bytes(tu, hidden)) + int(hidden) * gt.row_bytes(td, inter) + TT_BYTES
            + guard_bytes(layer, hidden, inter))


def fused_transient_bytes(rows: int, hidden: int, inter: int, top_k: int, act_bytes: int = 2) -> int:
    """What ONE tier call of the fused chain holds at its peak (``_GgufOps.prefill_tier_transient_bytes`` says of what), whatever this card's self-test has said so far: a plan is made before it."""
    t, h, i, k = max(0, int(rows)), int(hidden), int(inter), max(0, int(top_k))
    pad_i = -(-i // 512) * 512
    return int(t * ((0 if int(act_bytes) == 4 else 4 * h) + 24 * k + 12 * k * i + 4 * k * h + max(k * pad_i * 9 // 8, 4 * h))) + _llama_mmq_fixed(t)


def old_transient_bytes(rows: int, hidden: int, inter: int, top_k: int, act_bytes: int = 2) -> int:
    """The same of the older chain, the dearer one (with its lanes skipped, as it runs): what a card takes whose self-test has not passed. RTX 5090, 4 096 rows of DeepSeek-V4.1: 2 120 MiB by this and measured."""
    t, h, i, k = max(0, int(rows)), int(hidden), int(inter), max(0, int(top_k))
    return int(t * ((0 if int(act_bytes) == 4 else 4 * h) + 20 * k * i + 8 * k * h)) + _llama_mmq_fixed(t)


def first_call_bytes(rows: int, hidden: int, top_k: int) -> int:
    """What the first wide call of a type takes beside that: its kernel is compared with the older one once, and both copies of the rows' 8-bit inputs stand (RTX 3080, 4 096 rows: 1 559 MiB instead of 1 288)."""
    return int(rows) * int(top_k) * 2 * (int(hidden) * 9 // 8)


def tiles_everywhere() -> bool:
    """Are all of this start's experts of the types GGUF-TILES computes a prompt's calls of (``kernel_impl.gguf_tiles``)? Then a call's room on an RTX card is that kernel's (:func:`prompt_call_bytes`), whether it serves there or not."""
    from flliper.srt.expfmt.kernel_impl import gguf_routed

    types = _BOOT["types"]
    return bool(types) and all(tg == tu and tg in gguf_routed.TYPES and td in gguf_routed.TYPES for tg, tu, td in types.values())


def prompt_call_bytes(rows: int, hidden: int, inter: int, top_k: int, places: int = 512) -> int:
    """What ONE call of a prompt takes on an RTX card where :func:`tiles_everywhere`: GGUF-TILES' area and the sums it gives back, 4 H a row. The area is that of its longest call (``gguf_tiles.ROWS``), however short this one is: where
    these kernels do not serve -- not right on this card, no library, switched off, also in the running server -- the MMQ is given as many rows at a time as fit there (``gguf_tiles.in_pieces``), and a shorter area would be too small
    for them. ``places``: 24 bytes each."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles

    t = max(0, int(rows))
    return gguf_tiles.work_bytes(gguf_tiles.ROWS, max(0, int(top_k)), int(places), int(hidden), int(inter)) + 4 * int(hidden) * t if t else 0


_PRICE_SAID: Dict[str, str] = {}


def _note_price(verdict: str) -> None:
    """formhp-ggufpf-1031: one log line whenever the chain the planner prices a GGUF tier call at changes (fused <-> old), naming why."""
    import logging

    kind = "fused" if verdict == "fused" else "old"
    if _PRICE_SAID.get("kind") == kind and _PRICE_SAID.get("why") == verdict:
        return
    first = "kind" not in _PRICE_SAID
    _PRICE_SAID["kind"], _PRICE_SAID["why"] = kind, verdict
    if first and kind == "old" and verdict == "no-verdict":
        return  # the boot plan before the load-time self-test: the old price is the default, nothing changed yet
    logging.getLogger(__name__).info(
        "FORMHP-PLAN GGUF tier transient priced at the %s chain (%s) -- the fused chain's peak only while it serves on this card; a "
        "FAILED self-test / FLLIPER_FORMHP_GGUF_FUSE=0 / FLLIPER_FORMHP_GGUF_FUSE_PRICE=0 prices the old chain (formhp-ggufpf-1031)",
        kind, verdict)


def _largest_slot(hidden: int, inter: int) -> int:
    """The largest layer's :func:`gguf_arena_slot_bytes`, reckoned once for a checkpoint's types: a prompt's price asks for it some fifty times, and over 40 layers each time that was a third of the price's time (28 ms in front
    of every prompt, DeepSeek-V4.1)."""
    from flliper.srt.expfmt.kernel_impl.gguf_arena import row_pad_on

    one = {t: l for l, t in _BOOT["types"].items()}                    # (layers of the same types are of the same size)
    key = (frozenset(one), hidden, inter, row_pad_on())
    if key not in _LARGEST:
        _LARGEST[key] = max(gguf_arena_slot_bytes(l, hidden, inter) for l in one.values())
    return _LARGEST[key]


def _llama_mmq_serving() -> bool:
    """formhp-ggufpf-1031: llama.cpp's MoE MMQ may serve prefill tier calls on this process's card (built, not failed its check)."""
    try:
        from flliper.jit_kernel import gguf_llama_mmq as gl

        return bool(gl.serving())
    except Exception:  # noqa: BLE001 -- no module: the old kernels, no fixed term
        return False


def _llama_mmq_fixed(rows: int) -> int:
    """formhp-ggufpf-1031: the stream-k fixup of one llama.cpp MoE MMQ call (a fixed term of a pass, ``gguf_llama_mmq.FIXUP_BOUND_BYTES``)
    while that kernel may serve; 0 otherwise or for an empty call. Its q8_1 activations and routing are inside the per-token terms."""
    if int(rows) <= 0 or not _llama_mmq_serving():
        return 0
    from flliper.jit_kernel import gguf_llama_mmq as gl

    return int(gl.FIXUP_BOUND_BYTES)


def split_gate_up() -> bool:
    """True when some layer's gate and up differ in type: then EVERY arena of the boot keeps w1 / w3 apart (one field set per
    boot -- the swap codec and the payload sizes never change between layers)."""
    return any(t[0] != t[1] for t in _BOOT["types"].values())


def _projection(codes: torch.Tensor, t: int) -> Projection:
    return Projection(codes, torch.empty((int(codes.shape[0]), 0), dtype=torch.uint8), 1.0, None, None, int(t))


def _is_gguf_projection(p) -> bool:
    return isinstance(p, tuple) and len(p) >= 6 and isinstance(p[5], int) and p[0].dtype == torch.uint8 and p[1].numel() == 0


class _GgufOps(ExpertFormatOps):
    # ---- checkpoint -------------------------------------------------------------------------------------------------
    @staticmethod
    def detect(model_dir: str) -> Optional[str]:
        from flliper.srt.expfmt.loaders.gguf import detect_gguf

        if not enabled():
            from flliper.srt.layers.moe import gguf_layout

            if model_dir and gguf_layout.is_gguf_source(model_dir):
                # a GGUF directory carries a config.json copied from a safetensors export (the sibling layout: NVFP4's
                # quantization_config): falling through would boot it as THAT format -- refused by name instead
                raise ExpertFormatError(f"{model_dir}: GGUF checkpoint, but FLLIPER_FORMHP_GGUF=0 switches the GGUF entry off")
            return None
        ev = detect_gguf(model_dir)
        if ev:
            set_boot_checkpoint(model_dir)
        return ev

    @staticmethod
    def boot_adapter(model_dir: str):
        """A DeepSeek-V4.1 checkpoint's experts have an activation limit (config.json ``swiglu_limit``); every other GGUF set is read by the entry's first adapter."""
        from flliper.srt.expfmt.formats.exl3 import ds41_limit

        return DS41_ADAPTER if ds41_limit(model_dir) is not None else None

    @staticmethod
    def layer_descriptor(fmt, layer, role=None):
        """The ggml type of ``layer`` and ``role`` (gate / up / down; None = gate) as a descriptor."""
        tg, tu, td = _types_of(layer)
        r = str(role or "gate").replace("_proj", "")
        return gt.descriptor_for({"gate": tg, "up": tu, "down": td, "w13": tg, "w1": tg, "w3": tu, "w2": td}[r])

    @staticmethod
    def plan_layer_bytes(fmt, hidden, inter, layer):
        """Bytes ONE expert of ``layer`` holds in a GPU arena (the plan's per-layer slot price): the GgufArenaBlock fields as
        allocated -- w13 (or w1 + w3) + w2 + the int32 [3] types row ``tt`` -- exactly (test: equal to a built block).
        ``layer`` None = the largest layer (what one slot that holds ANY layer's expert needs: BAR1 posts, swap payloads)."""
        if layer is None:
            if not _BOOT["types"]:
                raise ExpertFormatError("GGUF expert format without a checkpoint type table")
            return _largest_slot(int(hidden), int(inter))
        return gguf_arena_slot_bytes(layer, hidden, inter)

    @staticmethod
    def arena_layer_bytes(fmt, hidden, inter):
        """Bytes of ONE arena slot = the largest layer's slot stride (registry.slot_layout: offsets / stride multiples of the
        lcm of the block sizes -- Strata PR #3788) PLUS the slot's types row ``tt`` (int32 [3], TT_BYTES): the bytes the built
        GgufArenaBlock holds per slot (formhp-conform-1031 R9)."""
        return max(slot_layout_of(l, hidden, inter)[1] + TT_BYTES for l in _BOOT["types"]) if _BOOT["types"] else 0

    @staticmethod
    def ckpt_layer_bytes(fmt, hidden, inter, layer=None):
        return layer_bytes(hidden, inter, layer)

    @staticmethod
    def cpu_layer_bytes(fmt, hidden, inter, layer=None):
        """formhp-planfmt-1031: the CPU tier's rows of ONE expert of ``layer`` ARE the checkpoint's blocks (``cold = gguf-rows-identity``,
        ``_cold_identity``): the checkpoint payload of that layer, per layer (None = the largest layer). Not the arena slot (no types
        row, no lcm stride) and never the largest layer for every layer."""
        return layer_bytes(hidden, inter, layer)

    @staticmethod
    def expert_source(model_dir: str):
        """The format's own checkpoint reader (thread-safe memory map): construction / CPU store sources delegate to it."""
        from flliper.srt.expfmt.loaders.gguf import GgufExpertSource

        return GgufExpertSource(model_dir)

    @staticmethod
    def checkpoint_identity(model_dir: str) -> str:
        """The CPU store's checkpoint key: the GGUF header digest (names, shapes, ggml types, offsets of every shard -- G4
        gguf_layout.header_digest) + the layout tag of the per-layer types; a requantised file never reuses a store."""
        from flliper.srt.layers.moe import gguf_layout

        tag, digest = gguf_layout.layout_for_source(gguf_layout.experts_source(model_dir))
        return f"{tag}:{digest}"

    @staticmethod
    def cpu_row_geometry(layer: int):
        """(gu shape, down shape) of one CPU row of ``layer`` (formhp_cpu_store per-layer geometry): gu [2I, rb] for one gate/up
        type, else the flat bytes of gate then up; down [H, rb_d]."""
        if not _BOOT["geometry"]:
            raise ExpertFormatError("GGUF CPU rows without the checkpoint geometry (set_boot_checkpoint first)")
        h, i = _BOOT["geometry"]
        tg, tu, td = _types_of(layer)
        gu = (2 * i, gt.row_bytes(tg, h)) if tg == tu else (i * (gt.row_bytes(tg, h) + gt.row_bytes(tu, h)),)
        return gu, (h, gt.row_bytes(td, i))

    @staticmethod
    def cpu_row_view(layer: int, gu, down, sg=1.0, su=1.0, sd=1.0):
        """The CPU tier's row object over placed bytes of ``layer`` (views, no copy)."""
        from flliper.srt.expfmt.kernel_impl.gguf_cpu import GgufCpuRows

        h, i = _BOOT["geometry"]
        tg, tu, td = _types_of(layer)
        return GgufCpuRows(gu, down, tg, tu, td, h, i)

    @staticmethod
    def cpu_row_reader(model_dir: str):
        """``read(layer, expert, gu, down)`` -- the checkpoint's bytes of one expert STRAIGHT into its placed CPU row (two writable byte views), as EXL3's: gate, up right behind it, and down, each of them one
        run of its tensor. No object of a tensor, no page-cache copy beside the row. ``read.places_of`` says where in the checkpoint each run lies and where in the row it goes."""
        import os

        from flliper.srt.expfmt.loaders.gguf import open_checkpoint

        ck = open_checkpoint(str(model_dir))
        at = {(l, p): ck.run_of(l, p) for l in ck.layers for p in ("gate", "up", "down")}
        fds = {f: os.open(f, os.O_RDONLY) for f in {v[0] for v in at.values()}}

        def runs(layer: int, expert: int):
            if not 0 <= int(expert) < ck.num_experts:
                raise ExpertFormatError(f"GGUF layer {layer}: expert {expert} outside 0..{ck.num_experts - 1}")
            end = 0
            for p in ("gate", "up", "down"):
                path, first, step, n = at[(int(layer), p)]
                yield path, first + int(expert) * step, n, "down" if p == "down" else "gu", 0 if p == "down" else end
                end += n

        def read(layer: int, expert: int, gu, down) -> None:
            room = {"gu": gu, "down": down}
            want = {part: sum(n for _f, _o, n, part_, _a in runs(layer, expert) if part_ == part) for part in room}
            for part, view in room.items():
                if len(view) != want[part]:
                    raise ExpertFormatError(f"GGUF layer {layer} expert {expert} {part}: {want[part]} B in the checkpoint, the row has {len(view)} B")
            for path, off, n, part, to in runs(layer, expert):
                view, done = room[part][to:to + n], 0
                while done < n:
                    got = os.preadv(fds[path], [view[done:]], off + done)
                    if got <= 0:
                        raise ExpertFormatError(f"{path}: short read at {off + done}")
                    done += got
                os.posix_fadvise(fds[path], off, n, os.POSIX_FADV_DONTNEED)

        read.places_of = lambda layer, expert: [(off, n, part, to) for _path, off, n, part, to in runs(layer, expert)]
        read.close = lambda: [os.close(fd) for fd in fds.values()]
        return read

    @staticmethod
    def cpu_row_fields(layer: int):
        """{field of a card's row: ("gu" | "down", byte offset, bytes)} in the CPU row of ``layer``. Not in it: the types row ``tt``, which is the layer's and stands in every slot since the arena was made, and the
        guard rows behind a slot, which are the arena's own."""
        h, i = _BOOT["geometry"]
        tg, tu, td = _types_of(layer)
        g, u, d = i * gt.row_bytes(tg, h), i * gt.row_bytes(tu, h), h * gt.row_bytes(td, i)
        return {**({"w1": ("gu", 0, g), "w3": ("gu", g, u)} if split_gate_up() else {"w13": ("gu", 0, g + u)}), "w2": ("down", 0, d)}

    _TT_SAID = [False]

    @staticmethod
    def payload_for_layer(fields, layer: int):
        """formhp-generic-1031: a swap payload of ``layer`` with the checkpoint's types of that layer in its ``tt`` (formb222: a
        payload's tt disagreed with its row bytes -> 'gate / up rows do not match their ggml types'); the first mismatch is named."""
        import logging

        want = torch.tensor([list(_types_of(layer))], dtype=torch.int32)
        tt = fields.get("tt")
        if tt is not None and tt.reshape(-1, 3)[0].tolist() == want[0].tolist():
            return fields
        if not _GgufOps._TT_SAID[0]:
            _GgufOps._TT_SAID[0] = True
            logging.getLogger(__name__).warning(
                "FORMHP-SWAP GGUF-TT layer %d: payload tt %s != checkpoint types %s -- the layer's types are taken (named once)",
                int(layer), None if tt is None else tt.reshape(-1, 3)[0].tolist(), want[0].tolist())
        out = dict(fields)
        out["tt"] = want.reshape(tuple(tt.shape) if tt is not None else (1, 3))
        return out

    @staticmethod
    def cpu_row_shapes(layer: int):
        """formhp-generic-1031: (gu, down) shapes of one CPU row of ``layer`` (``GgufCpuRows``: gu [2I, rb] for one gate / up
        type, else the flat gate + up bytes; down [H, rb_d]) -- the per-layer geometry the KV-elastic reserve rows are cut by."""
        h, i = _BOOT["geometry"]
        tg, tu, td = _types_of(layer)
        rg, ru = gt.row_bytes(tg, h), gt.row_bytes(tu, h)
        gu = (2 * i, rg) if tg == tu else (i * (rg + ru),)
        return gu, (h, gt.row_bytes(td, i))

    @staticmethod
    def owns_projection(proj) -> bool:
        return _is_gguf_projection(proj)

    @staticmethod
    def load_projection(model_dir, layer, expert, proj):
        from flliper.srt.expfmt.loaders.gguf import open_checkpoint

        return open_checkpoint(model_dir).read_projection(layer, expert, proj)

    @staticmethod
    def projection_from_tensors(tensors: Mapping[str, Any], name: str = ""):
        try:
            return _projection(tensors["gguf_blocks"], int(tensors["ggml_type"]))
        except KeyError as exc:
            raise ExpertFormatError(f"{name}: GGUF projection needs 'gguf_blocks' and 'ggml_type'") from exc

    @staticmethod
    def native_block(projs):
        from flliper.srt.expfmt.kernel_impl.gguf_arena import block_from_projections

        return block_from_projections(list(projs), split=split_gate_up())

    @staticmethod
    def dequant_projection_float64(proj):
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import dequantize

        a = dequantize(proj[0].cpu().numpy(), GGMLQuantizationType(int(proj[5])))
        return torch.from_numpy(a.astype("float64")).reshape(int(proj[0].shape[0]), -1)

    # ---- GPU arena --------------------------------------------------------------------------------------------------
    @staticmethod
    def marlin_block_from_layer(layer):
        """Form A's GGUF tier module (GGUFMoEMethod: ``w13_qweight`` [E, 2I, rb], ``w2_qweight``, the types on
        ``w13_qweight_type.weight_type`` / ``w2_qweight_type``) -> an arena block of VIEWS (no copy)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

        from flliper.srt.expfmt.kernel_impl.gguf_arena import prepare_types

        t13 = int(layer.w13_qweight_type.weight_type)
        t2 = int(layer.w2_qweight_type.weight_type)
        prepare_types(t13, t2)
        return GgufArenaBlock(w2=layer.w2_qweight.data, t1=t13, t3=t13, t2=t2, w13=layer.w13_qweight.data)

    @staticmethod
    def native_to_marlin(nb, param_dtype):
        """The native block IS the arena form (raw rows); a contiguous copy on the block's device."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

        from flliper.srt.expfmt.kernel_impl.gguf_arena import prepare_types

        from flliper.srt.expfmt.kernel_impl.gguf_arena import field_cols, field_type, guarded_copy

        # formhp-ggufpad-1031: a field whose K the llama.cpp MMQ reads past gets zeroed guard rows behind every slot (else a plain copy)
        kw = {f: guarded_copy(getattr(nb, f), field_type(nb, f), field_cols(nb, f), copy=True) for f in nb.fields() if f != "tt"}
        blk = GgufArenaBlock(t1=nb.t1, t3=nb.t3, t2=nb.t2, **kw)
        if blk.w2.is_cuda:
            prepare_types(blk.t1, blk.t3, blk.t2)  # load time: arm the IQ-MMQ JIT / the G12 IQ3_S rule on this card
        return blk

    @staticmethod
    def marlin_to_projections(block, slot):
        from flliper.srt.expfmt.kernel_impl.gguf_arena import slot_projections

        return slot_projections(block, slot)

    @staticmethod
    def check_arena_block(fmt, block, hidden):
        from flliper.srt.expfmt.kernel_impl.gguf_arena import check_block

        return check_block(block, hidden)

    @staticmethod
    def arena_fields(fmt):
        return (("w1", "w3", "w2") if split_gate_up() else ("w13", "w2")) + ("tt",)

    @staticmethod
    def payload_to_projections(fields):
        from flliper.srt.expfmt.kernel_impl.gguf_arena import payload_to_projections

        return payload_to_projections(fields)

    @staticmethod
    def arena_precision(fmt):
        """(arith, kernel) of a GGUF arena for FORMHP-EXPREC / FORMHP-PRECISION (formhp-gguf-boot-1031): llama.cpp's number handling
        -- q8_1 activations, mmvq / mmq / IQ-MMQ per type and batch (``gguf_arena.kernel_for``) -- or the a16 measurement switch."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import arith

        return ("q8_1(llama.cpp)" if arith() == "llama" else "a16(measurement)"), "llama-cuda-gguf-moe"

    @staticmethod
    def owns_arena(block) -> bool:
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

        return isinstance(block, GgufArenaBlock)

    @staticmethod
    def masked_moe(hidden_states, arena, ids_local, topk_weights, **kw):
        from flliper.srt.expfmt.kernel_impl.gguf_arena import masked_moe

        return masked_moe(hidden_states, arena, ids_local, topk_weights, **kw)

    @staticmethod
    def prefill_tier_transient_bytes(fmt, rows, hidden, inter, top_k, act_bytes=2):
        """What a prompt's call takes on this card: :func:`prompt_call_bytes` where every layer goes that way, else the MMQ's."""
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        if ga.arith() == "llama" and tiles_everywhere():
            return prompt_call_bytes(rows, hidden, inter, top_k)
        return _GgufOps.mmq_transient_bytes(fmt, rows, hidden, inter, top_k, act_bytes)

    @staticmethod
    def mmq_transient_bytes(fmt, rows, hidden, inter, top_k, act_bytes=2):
        """formhp-ggufroom-1031: the tensors ONE tier call (``gguf_arena._llama``, llama arithmetic) of ``rows`` tokens holds together
        at its peak, counted from the code (every term is a live Python reference at that point, so this is a LOWER bound of the
        call's peak; kernel-internal align buffers and the allocator's rounding come on top). Per token, k = top_k lanes, fp32:

        * ``xf = x.float()`` 4H (when the wire is not fp32 already)
        * ``gu`` [k, 2I] 8kI -- alive to the end (the local keeps the storage of the ``g`` / ``u`` views)
        * lane skip (``FLLIPER_FORMHP_GGUF_LANE_SKIP``, default on; prefill rows take an MMQ family): ``g`` / ``u`` re-made by
          ``torch.where`` 8kI, ``h`` 4kI, ``y`` [k, H] 4kH and its ``torch.where`` copy 4kH at once -> 4H + 20kI + 8kH
        * without lane skip: ``h`` 4kI + ``y`` 4kH + max(q8_1 of ``h`` 1.125kI, the weighted sum's two [H] temporaries 8H)

        Qwen3.8-Flash-Next (H 2560, I 640, k 10) with lane skip: 343 040 B per token = 670 MiB at a 2048-row sub-chunk, against the
        Marlin chain's 69 160 B (``expfmt.entry.marlin_tier_transient_bytes``). ``FLLIPER_FORMHP_GGUF_ARITH=a16`` (a measurement
        switch, eager per-slot loop) is priced as the Marlin chain: no excess booked -- the boot's own measurements price it."""
        from flliper.srt.expfmt.entry import marlin_tier_transient_bytes
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
        from flliper.srt.expfmt.kernel_impl import gguf_fuse

        t, h, i, k = max(0, int(rows)), int(hidden), int(inter), max(0, int(top_k))
        if ga.arith() == "a16":
            return marlin_tier_transient_bytes(t, h, i, k, act_bytes)
        xf = 0 if int(act_bytes) == 4 else 4 * h
        verdict = gguf_fuse.price_verdict()
        _note_price(verdict)
        if verdict == "fused":
            # formhp-ggufpf-1031: the fused chain (gguf_arena._llama_fused) serves on this card -- its own peak, counted from that code:
            # prep's safe / ids_live int32 + weights fp32 (12k), ``xf`` 4H, ``gu`` [k, 2I] 8kI, ``h`` (gguf_fuse.swiglu) 4kI and ``y``
            # [k, H] 4kH all alive at the end (locals), plus the larger of the down GEMM's q8_1 copy of ``h`` (K padded to 512 by both
            # MMQ families: k * pad512(I) / 32 * 36 B) and ksum's output (4H at most, out_fp32) -- no ``where`` copies (the masks are
            # inside swiglu / ksum). 12k more for the routing the llama.cpp MoE MMQ keeps (ids_src1 / ids_dst, gguf_llama_mmq). H 2560,
            # I 640, k 10: 201 200 B per token (the old chain: 343 040). Falls back to the old chain's price by itself: the verdict is
            # this card's self-test (a FAILED one = the old chain serves), and no verdict yet prices the old chain.
            return fused_transient_bytes(t, h, i, k, act_bytes)
        if ga.lane_skip_on():
            per = xf + 20 * k * i + 8 * k * h
        else:
            per = xf + 8 * k * i + 4 * k * i + 4 * k * h + max((9 * k * i + 7) // 8, 8 * h)
        return int(t * per) + _llama_mmq_fixed(t)

    @staticmethod
    def slot_buffer(fmt, role, n, row_shape, device=None):
        """formhp-ggufpad-1031: ``n`` slots of field ``role`` for an arena kernel: the down field (``w2`` [H, rb_d]) of a layer whose
        K = I the llama.cpp MMQ step reads past gets zeroed guard rows behind every slot (``gguf_arena.alloc_slots``); a row shape
        several layers share takes the most guard rows any of them needs (a ring half is reused across layers of one shape)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import alloc_slots

        rs = tuple(int(x) for x in row_shape)
        g = slot_guard_rows_for(str(role), rs)
        if len(rs) != 2:
            return torch.empty((int(n), *rs), dtype=torch.uint8, device=device)
        return alloc_slots(int(n), rs[0], rs[1], g, device)

    @staticmethod
    def prefill_tier_price_key(fmt):
        """formhp-ggufpf-1031: the fused-chain verdict the price above reads (``gguf_fuse.price_verdict``) -- the planner's memo key."""
        from flliper.srt.expfmt.kernel_impl import gguf_fuse

        return (gguf_fuse.price_verdict(), _llama_mmq_serving(), tiles_everywhere())

    # ---- the swap mover's device converters (formhp-gguf-mover-1031) --------------------------------------------------------
    # GGUF rows and GGUF arena are the SAME ggml bytes (cold = gguf-rows-identity): the card-side converters are byte copies on the
    # mover's device, cut by the layer's own geometry. What differs per layer is the ggml type triple (and so the row widths): the
    # mover groups a batch by ``device_row_key`` / ``device_payload_keys`` and hands each group's key on -- one batch never mixes
    # two type triples. Bit-equal to the per-expert reference (``rows_from_projections`` / ``block_from_projections`` /
    # ``native_to_marlin``; fdev_selfcheck pins it on the card, once per distinct type triple of the boot).
    @staticmethod
    def device_row_key(e):
        """The group key of a CPU row (``GgufCpuRows``): its (gate, up, down) ggml types."""
        return (int(e.tg), int(e.tu), int(e.td))

    @staticmethod
    def device_payload_keys(parts):
        """The group key of every payload of ``parts`` (``{field: [tensor per expert]}``): its ``tt`` row, read in ONE host read."""
        tt = torch.stack([t.reshape(-1)[:3] for t in parts["tt"]]).to("cpu")
        return [tuple(int(x) for x in r) for r in tt.tolist()]

    @staticmethod
    def layer_payload_key(layer: int):
        """The same key for a payload of ``layer`` that is not there yet."""
        return _types_of(layer)

    @staticmethod
    def device_block_from_fields(st, key):
        """Stacked payload fields ``{field: [n, ...]}`` of ONE type triple (``key``) -> the arena block over them (no copy)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

        t1, t3, t2 = (int(x) for x in key)
        tt = st["tt"].reshape(-1, 3).to(torch.int32).contiguous()
        return GgufArenaBlock(w2=st["w2"], t1=t1, t3=t3, t2=t2, w13=st.get("w13"), w1=st.get("w1"), w3=st.get("w3"), tt=tt)

    @staticmethod
    def device_rows_to_marlin(gu, down, param_dtype=None, key=None):
        """Stacked CPU rows of ONE type triple (``gu`` [n, 2I, rb] | the flat gate + up bytes [n, I*(rb_g+rb_u)], ``down`` [n, H, rb_d],
        on the conversion device) -> the arena block: the same bytes, cut into w13 (or w1 / w3, as the boot's field set says) and w2."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock, prepare_types

        if key is None:
            raise ExpertFormatError("GGUF device rows -> arena needs the rows' ggml types (key=)")
        tg, tu, td = (int(x) for x in key)
        n, h = int(gu.shape[0]), int(down.shape[1])
        rg, ru, rd = gt.row_bytes(tg, h), gt.row_bytes(tu, h), int(down.shape[2])
        if gu.dim() == 3:
            if tg != tu:
                raise ExpertFormatError(f"GGUF device rows: 3-d gate/up rows need one type for gate and up, got {tg} / {tu}")
            i = int(gu.shape[1]) // 2
            gate, up = gu[:, :i], gu[:, i:]
            if int(gu.shape[1]) != 2 * i or int(gu.shape[2]) != rg:
                raise ExpertFormatError(f"GGUF device rows: gate/up rows {tuple(gu.shape)} do not match type {tg} at H={h} (row {rg} B)")
        else:
            i = int(gu.shape[1]) // (rg + ru)
            if i * (rg + ru) != int(gu.shape[1]):
                raise ExpertFormatError(f"GGUF device rows: flat gate/up bytes {int(gu.shape[1])} are no multiple of {rg + ru} (types {tg}/{tu}, H={h})")
            gate, up = gu[:, :i * rg].reshape(n, i, rg), gu[:, i * rg:].reshape(n, i, ru)
        if int(down.shape[1]) != h or rd != gt.row_bytes(td, i):
            raise ExpertFormatError(f"GGUF device rows: down rows {tuple(down.shape)} do not match type {td} at I={i} (row {gt.row_bytes(td, i)} B)")
        cp = torch.contiguous_format
        # formhp-review7-1031: NO guard rows here. This block is the swap mover's TRANSIENT payload stack (ExpertLayoutMover._fdev_rows_to_marlin
        # -> mailbox packs, host-slot writes, the BAR1 CPU -> 3080 leg), never an arena a kernel reads: a guarded w2 is not contiguous and
        # pushed every one of those legs off its one-copy path (pack_fields_rows_direct / the C++ pack / _pack_field_ops / write_fields
        # -> the per-expert legacy copies) for nothing. The slots it lands in carry their own guard (the arena's).
        w2 = down.clone(memory_format=cp)
        if tg == tu and not split_gate_up():
            blk = GgufArenaBlock(w2=w2, t1=tg, t3=tu, t2=td, w13=gu.clone(memory_format=cp))
        else:
            blk = GgufArenaBlock(w2=w2, t1=tg, t3=tu, t2=td, w1=gate.clone(memory_format=cp), w3=up.clone(memory_format=cp))
        if blk.w2.is_cuda:
            prepare_types(tg, tu, td)  # as native_to_marlin: arm the IQ-MMQ JIT / the G12 rule on this card
        return blk

    @staticmethod
    def identity_plan(rows, key, device):
        """formhp-ggufident-1031 (``ExpertFormat.layout_identity``): the CPU rows ``rows`` (ONE type triple ``key``, n experts) -> the
        arena payload fields as a byte-copy PLAN for the swap engine, no conversion: ``(fields, copies, zeros)``.

        ``fields`` = ``{name: tensor}`` allocated on ``device`` exactly as :meth:`device_rows_to_marlin` would hand them out (w13, or w1 / w3
        as the boot's field set says, w2 plain, tt) -- but NOT yet filled; formhp-review7-1031: no guard rows, the transient payload stack is
        contiguous and the arena slots it lands in carry their own guard; ``copies`` = ``[(field, src, src_off, nbytes)]``: per expert ``nbytes`` bytes from byte ``src_off`` of
        the row's ``src`` ('gu' | 'down') into slot b of ``field``; ``zeros`` = ``[]`` (kept in the signature: a format whose payload carries
        guard bytes lists them here as ``(field, nbytes)`` behind every slot). None = not a plan of this format's (rows of another shape / not contiguous uint8): the caller keeps
        its converter. Bytes equal :meth:`device_rows_to_marlin` (test_formhp_ggufident_1031)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import (GgufArenaBlock, types_tensor, prepare_types)

        if not rows or key is None:
            return None
        tg, tu, td = (int(x) for x in key)
        e0 = rows[0]
        h, i = int(e0.n_embd), int(e0.n_ff)
        rg, ru, rd = gt.row_bytes(tg, h), gt.row_bytes(tu, h), gt.row_bytes(td, i)
        gu_b, dn_b = i * (rg + ru), h * rd
        for e in rows:
            if (e.gu.dtype != torch.uint8 or e.down.dtype != torch.uint8 or e.gu.device.type != "cpu" or e.down.device.type != "cpu"
                    or not e.gu.is_contiguous() or not e.down.is_contiguous() or int(e.gu.numel()) != gu_b
                    or int(e.down.numel()) != dn_b or (int(e.n_embd), int(e.n_ff)) != (h, i)):
                return None
        n = len(rows)
        dev = torch.device(device)
        fields, copies, zeros = {}, [], []

        def slots(name, nrows, rb):  # plain contiguous slot stacks, as device_rows_to_marlin (review7): no guard rows, no ZERO ops
            fields[name] = torch.empty((n, nrows, rb), dtype=torch.uint8, device=dev)

        if tg == tu and not split_gate_up():
            slots("w13", 2 * i, rg)
            copies.append(("w13", "gu", 0, gu_b))
        else:
            slots("w1", i, rg)
            slots("w3", i, ru)
            copies += [("w1", "gu", 0, i * rg), ("w3", "gu", i * rg, i * ru)]
        slots("w2", h, rd)  # formhp-review7-1031: the transient payload stack carries NO guard rows (the arena slots it lands in have their own)
        copies.append(("w2", "down", 0, dn_b))
        fields["tt"] = types_tensor(tg, tu, td, n, dev)
        if dev.type == "cuda":
            prepare_types(tg, tu, td)  # as native_to_marlin: arm the IQ-MMQ JIT / the G12 rule on this card
        order = GgufArenaBlock(w2=fields["w2"], t1=tg, t3=tu, t2=td, w13=fields.get("w13"), w1=fields.get("w1"), w3=fields.get("w3"),
                               tt=fields["tt"]).fields()
        return {f: fields[f] for f in order}, copies, zeros

    @staticmethod
    def device_marlin_to_rows(block, ids=None):
        """Arena block (of ONE type triple) -> stacked ``(gu, down)`` CPU rows on the block's device: ``gu`` [n, 2I, rb] for one
        gate / up type, else the flat gate then up bytes [n, I*(rb_g+rb_u)]; ``down`` [n, H, rb_d] -- copies of the slots' bytes."""
        def sel(t):
            if ids is None:
                return t.clone(memory_format=torch.contiguous_format)
            return t.index_select(0, torch.as_tensor([int(x) for x in ids], device=t.device))

        down = sel(block.w2)
        if block.w13 is not None:
            return sel(block.w13), down
        w1, w3 = sel(block.w1), sel(block.w3)
        n = int(w1.shape[0])
        if int(block.t1) == int(block.t3):
            return torch.cat([w1, w3], 1), down
        return torch.cat([w1.reshape(n, -1), w3.reshape(n, -1)], 1), down

    @staticmethod
    def device_slots_to_rows(block, ids):
        """formhp-ggufpf-1031: slots ``ids`` of an arena block -> stacked CPU rows ``(gu, down)`` on the block's device -- ONE gather per
        field (GGUF arena == CPU rows: :meth:`device_marlin_to_rows` with ids, the same bytes the payload path reaches through
        per-expert copies). None for a block that is not a single-type GGUF arena block (the mover keeps its old path)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

        if not isinstance(block, GgufArenaBlock):
            return None
        tt = getattr(block, "tt", None)
        if tt is not None and tt.device.type == "cpu" and tt.numel():
            want = torch.tensor([int(block.t1), int(block.t3), int(block.t2)], dtype=tt.dtype)
            if not bool((tt.reshape(-1, 3) == want).all()):
                return None  # a block whose slots carry other types than its own: the per-payload path groups by tt
        return _GgufOps.device_marlin_to_rows(block, list(ids))

    @staticmethod
    def device_row_objects(gu, down, block):
        """The CPU-tier row objects over stacked converted rows (``GgufCpuRows``, the block's types and geometry)."""
        from flliper.srt.expfmt.kernel_impl.gguf_cpu import GgufCpuRows

        h, i = int(block.hidden), int(block.inter)
        return [GgufCpuRows(gu[b].contiguous(), down[b].contiguous(), int(block.t1), int(block.t3), int(block.t2), h, i)
                for b in range(int(gu.shape[0]))]

    # ---- CPU tier / cold ring -----------------------------------------------------------------------------------------
    @staticmethod
    def ggml_from_native(gate, up, down):
        from flliper.srt.expfmt.kernel_impl.gguf_cpu import rows_from_projections

        return rows_from_projections(gate, up, down)

    @staticmethod
    def native_from_ggml(e):
        from flliper.srt.expfmt.kernel_impl.gguf_cpu import projections_from_rows

        return projections_from_rows(e)

    @staticmethod
    def cold_convert():
        """The ring's rows as an arena block. Where no slot needs guard rows behind it (:func:`plain_rows`) also ``views``: a partner card's window computes its staged rows where they lie (formhp_peer_cold)."""
        return _cold_rows if plain_rows() else _cold_identity

    @staticmethod
    def zc_row_moe(layer, gu_view, down_view, hidden_states, slots, weights, sg=None, su=None, sd=None, stage=None):
        """formhp-coldh2d-1031: the zero-copy assist -- the CPU rows of ``layer`` (= arena rows) through their mapped strided views
        (``gu_view`` [R, 2I, rb] or [R, I*(rb_g+rb_u)] flat, ``down_view`` [R, H, rb_d]) with the arena's own llama.cpp kernels (the
        MMQ families walk experts by W.stride(0)); ``slots`` = CPU row ids the card owns (-1 else) -> fp32 [T, H]. GGUF rows carry no
        second-level factors (sg / su / sd ignored)."""
        from flliper.srt.expfmt.kernel_impl.gguf_arena import masked_moe

        blk = _zc_block(int(layer), gu_view, down_view)
        return masked_moe(hidden_states, blk, slots, weights, out_fp32=True, strided=True)


_ZC_BLOCKS: Dict[Tuple[int, int, int], Any] = {}


def _zc_block(layer: int, gu_view, down_view):
    """The zero-copy arena block of ``layer`` over its mapped views, built once (its types row is a device tensor: no host copy inside
    a captured window)."""
    from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

    key = (layer, int(gu_view.data_ptr()), int(down_view.data_ptr()))
    blk = _ZC_BLOCKS.get(key)
    if blk is None:
        h, i = _BOOT["geometry"]
        tg, tu, td = _types_of(layer)
        R = int(gu_view.shape[0])
        if gu_view.dim() == 3:
            blk = GgufArenaBlock(w2=down_view, t1=tg, t3=tu, t2=td, w13=gu_view)
        else:  # gate / up of different types: the flat row = gate rows then up rows
            rg, ru = gt.row_bytes(tg, h), gt.row_bytes(tu, h)
            st = int(gu_view.stride(0))
            w1 = gu_view.as_strided((R, i, rg), (st, rg, 1), gu_view.storage_offset())
            w3 = gu_view.as_strided((R, i, ru), (st, ru, 1), gu_view.storage_offset() + i * rg)
            blk = GgufArenaBlock(w2=down_view, t1=tg, t3=tu, t2=td, w1=w1, w3=w3)
        _ZC_BLOCKS[key] = blk
    return blk


def _cold_identity(w13_gate_up, w2, gs13=None, gs2=None, *, layer=None, types=None):
    """The cold ring's converter: the ring halves hold CPU rows (= arena rows) -> an arena block of VIEWS, no kernel. The types
    come from ``types`` / ``layer`` (formhp_cold_stream passes the layer to converters with ``wants_layer``), or from the boot's
    table when every layer has one triple."""
    from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

    if types is None:
        if layer is not None:
            types = _types_of(layer)
        else:
            uniq = set(_BOOT["types"].values())
            if len(uniq) != 1:
                raise ExpertFormatError("GGUF cold ring: the layer's types are needed (mixed per-layer types) -- pass layer=")
            types = next(iter(uniq))
    t1, t3, t2 = (int(x) for x in types)
    if t1 != t3:
        raise ExpertFormatError("GGUF cold ring: gate / up of different types do not fit one ring row (refused by name)")
    return GgufArenaBlock(w2=w2, t1=t1, t3=t3, t2=t2, w13=w13_gate_up)


_cold_identity.wants_layer = True  # type: ignore[attr-defined]
#: formhp-coldh2d-1031: ring rows ARE arena rows -- the cold ring may compute a whole layer in ONE arena-kernel call over its ring
_cold_identity.grouped = True  # type: ignore[attr-defined]


def plain_rows() -> bool:
    """Is an expert in RAM byte for byte what a card's arena holds of it: one field for gate and up, and no layer whose slots carry guard rows (:func:`_guards`)?"""
    if not _BOOT["types"] or not _BOOT["geometry"] or split_gate_up():
        return False
    h, i = _BOOT["geometry"]
    return all(t[0] == t[1] and not any(_guards(*t, h, i)) for t in set(_BOOT["types"].values()))


def _cold_rows(w13_gate_up, w2, gs13=None, gs2=None, *, layer=None, types=None):
    """:func:`_cold_identity`, for rows that are plain."""
    return _cold_identity(w13_gate_up, w2, gs13, gs2, layer=layer, types=types)


_cold_rows.views = _cold_identity  # type: ignore[attr-defined]
_cold_rows.wants_layer = True  # type: ignore[attr-defined]
_cold_rows.grouped = True  # type: ignore[attr-defined]


class GgufLoadAdapter(LoadAdapter):
    """The GGUF load adapter: ``read`` slices the experts out of the memory-mapped ``.gguf`` shard(s) (loaders/gguf.py)."""

    def read(self, model_dir: str, layer: int, expert: int, proj: str):  # noqa: D102
        from flliper.srt.expfmt.loaders.gguf import open_checkpoint

        if proj not in ("gate_proj", "up_proj", "down_proj"):
            raise ValueError(f"unknown expert projection {proj!r}")
        return open_checkpoint(model_dir).read_projection(int(layer), int(expert), proj)


def _detect_adapter(model_dir, cfg, hq):
    if not model_dir or not enabled():
        return None
    from flliper.srt.expfmt.loaders.gguf import detect_gguf

    ev = detect_gguf(model_dir)
    return (DESCRIPTOR, ev) if ev else None


GGUF = ExpertFormat(
    "gguf", group=256, has_global_scale=False, ckpt_scale_bytes=2, marlin_scale_bytes=0, marlin_scalar="none",
    arena_kind=ARENA_GGUF, marlin_scale_dtype="uint8", zc_wfmt=-1, cpu_kernel_name="gguf-ggml", store_layout="formhp-cpu-gguf-blocks/1",
    gpu_layout_kernels=False, exprec_chains=False, fp4_tensor_cores=False,
    layer_params=(("w13", "w13_qweight"), ("w2", "w2_qweight")), born_in_place=False, ckpt_suffixes=("gguf_blocks", "ggml_type"),
    peer_arena_rss_anon=True, layout_identity=True, descriptor=DESCRIPTOR)  # formhp-planfmt-1031: formb218 TP1/TP2 RssAnon = arena bytes + base


class GgufDs41Adapter(GgufLoadAdapter):
    """Gated experts whose activation has a limit: ``down(silu(min(gate x, c)) * clip(up x, -c, c))``. The blocks are named and lie as in any GGUF set (gate / up / down = the EXL3 export's w1 / w3 / w2, the
    experts by the same numbers)."""

    def kernel_words(self) -> dict:
        from flliper.srt.expfmt.formats.exl3 import DS41_ADAPTER as _x

        return _x.kernel_words()


register_format(GGUF, _GgufOps)
register_adapter(GgufLoadAdapter("gguf-blocks", "gguf", _detect_adapter, ("gguf_blocks", "ggml_type"),
                                 _GgufOps.projection_from_tensors))
#: (chosen by ``boot_adapter`` alone, never by asking around: it recognises nothing of its own)
DS41_ADAPTER = GgufDs41Adapter("ds41-gguf", "gguf", lambda *_a: None, ("gguf_blocks", "ggml_type"), _GgufOps.projection_from_tensors)
register_adapter(DS41_ADAPTER)


def _types_supported(d: FormatDescriptor, allowed) -> bool:
    if d.packing != "gguf-block":
        return False
    if d.gguf_type and d.gguf_type != "MIXED":
        return gt.ggml_type(d.gguf_type).id in allowed
    tt = _BOOT["types"]
    return bool(tt) and all(t in allowed for tri in tt.values() for t in tri)


register_kernel(KernelEntry("llama-cuda-gguf-moe", "gpu_arena", lambda d: _types_supported(d, gt.GPU_MMVQ_TYPES), (86, 120),
                            note="layers/quantization/gguf.fused_moe_gguf: mmvq ggml_moe_a8_vec / mmq ggml_moe_a8 / IQ-MMQ JIT (q8_1)", limit=True))
register_kernel(KernelEntry("ggml-cpu-vec-dot-q8", "cpu", lambda d: _types_supported(d, gt.CPU_A16_TYPES), limit=True,
                            note="kernel_impl/gguf_cpu.py: quantize_row_q8_* + ggml_vec_dot_*_q8_* (vendored ggml-cpu), the limit by gguf_cpu.configure"))
def _zc_types() -> frozenset:
    """ggml types with a MoE kernel that walks experts by a byte stride (mmq / IQ-MMQ): the zero-copy assist over mapped rows."""
    from flliper.jit_kernel import gguf_iq_mmq_policy as pol
    from flliper.srt.layers.quantization import gguf as fa

    return frozenset(int(t) for t in fa.MMQ_QUANT_TYPES) | frozenset(int(t) for t in pol.IQ_MMQ_TYPES)


def _zc_on() -> bool:
    return os.environ.get("FLLIPER_FORMHP_GGUF_ZC", "1").strip().lower() not in ("0", "off", "false")


# formhp-coldh2d-1031 (a stage refusing a format is a defect): the zero-copy assist reads the GGUF CPU rows (= arena rows)
# through mapped strided views with the arena's own MMQ kernels; only a type that has no strided MoE kernel at all (mmvq-only, e.g.
# IQ1_M) stays refused -- by name, per type
register_kernel(KernelEntry("gguf-zc-mapped-mmq", "zc", lambda d: _zc_on() and _types_supported(d, _zc_types()), (86, 120),
                            note="mapped host rows -> gguf_arena.masked_moe(strided): ggml_moe_a8 / IQ-MMQ with exp_stride (q8_1)", limit=True))
register_refusal("zc", lambda d: d.packing == "gguf-block",
                 "a ggml type without a strided MoE kernel (mmvq reads contiguous experts only) or FLLIPER_FORMHP_GGUF_ZC=0",
                 name="refuse-zc-gguf")
register_kernel(KernelEntry("gguf-rows-identity", "cold", lambda d: _types_supported(d, gt.GPU_MMVQ_TYPES) and not split_gate_up(),
                            note="CPU rows == arena rows (one type for gate and up)"))
