# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (2): the expert format ``exl3`` -- ExLlamaV3 trellis-quantised routed experts, kept as the checkpoint ships them.


The entry in one sentence: ONE byte form on every tier. The arena (``kernel_impl/exl3_arena.Exl3ArenaBlock``: six fields, one slot per
expert), the CPU rows (``kernel_impl/exl3_rows``: the same fields as two byte runs), the swap payload and the store all hold the
checkpoint's trellis / suh / svh bytes; every kernel decodes them itself. So ``layout_identity``: a move between tiers is byte copies,
the cold ring's rows ARE an arena, and nothing in this file converts a value.

Per layer the bit rate K may differ (the mixed checkpoints of the same model: 3 / 3.5 / 4 / 5 bits); it is read from the shard headers
(``model_loader.exl3_dense.expert_bits``) when the checkpoint is detected and prices every layer's slot. Half-integer rates and layers
whose experts are not one row size are refused by name there.

Stages: ``gpu_arena`` = ExLlamaV3's fused MoE kernel through pointer tables (kernel_impl/exl3_cuda, sm_86 / sm_120); ``cold`` = the
rows as they are; ``cpu`` and ``zc`` are NOT wired yet and say so by name (the CPU kernel is ExLlamaV3's cpu/moe_mul1.cpp, the
zero-copy assist is the arena kernel over pointer tables into the mapped rows).

Fremdprojekte: ExLlamaV3 (turboderp-org, MIT) -- format and kernels; sglang-exl3 (vcruz305, Apache-2.0) -- the module parameter names.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import ExpertFormat, ExpertFormatOps, register_format
from flliper.srt.expfmt.registry import KernelEntry, LoadAdapter, register_adapter, register_kernel, register_refusal

__all__ = ["EXL3", "ARENA_EXL3", "DESCRIPTOR", "set_boot_checkpoint", "boot_bits", "layer_bits", "boot_codebook"]

ARENA_EXL3 = "exl3"
#: the entry's own axes (K of the 4.05 bpw checkpoint); a layer's real K is ``layer_descriptor`` / ``layer_bits``
DESCRIPTOR = FormatDescriptor("trellis", 4, 256, "float16", "exl3")
#: the boot's checkpoint: per-layer (K gate/up, K down), the experts' (hidden, inter), the codebook
_BOOT: Dict[str, Any] = {"dir": None, "bits": {}, "geometry": None, "codebook": None}


def set_boot_checkpoint(model_dir: Optional[str]) -> None:
    """Read the per-layer bit rates, the geometry and the codebook of ``model_dir`` (headers only); None = forget."""
    if not model_dir:
        _BOOT.update(dir=None, bits={}, geometry=None, codebook=None)
        return
    from flliper.srt.model_loader import exl3_dense as xd

    q = xd.quant_config(model_dir)
    if q is None:
        raise ExpertFormatError(f"{model_dir}: not an EXL3 checkpoint (no quantization_config with quant_method exl3)")
    try:
        tab = {k[1]: v for k, v in xd.expert_bits(model_dir).items() if k[0] == "lm"}
    except xd.Exl3DenseError as exc:
        raise ExpertFormatError(str(exc)) from exc
    if not tab:
        raise ExpertFormatError(f"{model_dir}: EXL3 checkpoint without routed experts (…layers.N.mlp.experts.E.<proj>.trellis | layers.N.experts.E.w1|w2.trellis)")
    geo = {(v[3], v[4]) for v in tab.values()}
    if len(geo) != 1:
        raise ExpertFormatError(f"{model_dir}: routed experts of several geometries {sorted(geo)}")
    cb = str(q.get("codebook") or "3inst").lower()
    if cb not in codec.CODEBOOKS:
        raise ExpertFormatError(f"{model_dir}: EXL3 codebook {cb!r} not in {tuple(codec.CODEBOOKS)}")
    _BOOT.update(dir=str(model_dir), bits={int(l): (codec.as_rate(v[0]), codec.as_rate(v[2])) for l, v in tab.items()}, geometry=next(iter(geo)), codebook=cb)


def boot_bits() -> Dict[int, Tuple[int, int]]:
    return dict(_BOOT["bits"])


def boot_codebook() -> str:
    if not _BOOT["codebook"]:
        raise ExpertFormatError("EXL3 expert format without a checkpoint (set_boot_checkpoint first)")
    return str(_BOOT["codebook"])


def boot_layers() -> Tuple[int, ...]:
    """The layers of the boot checkpoint that hold routed experts."""
    return tuple(sorted(int(l) for l in _BOOT["bits"]))


def layer_bits(layer: Optional[int]) -> Tuple[int, int]:
    """(K gate/up, K down) of ``layer``; None = the dearest layer (what a slot that holds any layer's expert needs)."""
    bits = _BOOT["bits"]
    if not bits:
        raise ExpertFormatError("EXL3 expert format without a checkpoint (set_boot_checkpoint first)")
    if layer is None:
        return max(bits.values(), key=lambda kk: 2 * kk[0] + kk[1])
    if int(layer) not in bits:
        raise ExpertFormatError(f"EXL3 checkpoint has no routed experts on layer {layer} (layers {min(bits)}..{max(bits)})")
    return bits[int(layer)]


def _geometry() -> Tuple[int, int]:
    if not _BOOT["geometry"]:
        raise ExpertFormatError("EXL3 expert format without the checkpoint geometry (set_boot_checkpoint first)")
    return _BOOT["geometry"]


def cpu_geometry() -> Tuple[int, int]:
    """(hidden, inter) of the boot's routed experts -- what the CPU kernel is configured with (layers/moe/formhp_cpu_nvfp4_avx2
    register_ext_kernel)."""
    return _geometry()


def _slot_bytes(hidden: int, inter: int, layer: Optional[int]) -> int:
    from flliper.srt.expfmt.kernel_impl.exl3_arena import slot_bytes

    k13, k2 = layer_bits(layer)
    return slot_bytes(hidden, inter, k13, k2)


def _is_projection(p) -> bool:
    try:
        return (isinstance(p[0], torch.Tensor) and p[0].dtype == torch.int16 and p[0].dim() == 3 and int(p[0].shape[-1]) % 8 == 0
                and isinstance(p[1], torch.Tensor) and p[1].dtype == torch.float16
                and int(p[1].numel()) == 16 * (int(p[0].shape[0]) + int(p[0].shape[1])))
    except Exception:  # noqa: BLE001 -- anything that is not our record
        return False


def _from_tensors(tensors: Mapping[str, Any], name: str = ""):
    from flliper.srt.expfmt.kernel_impl import exl3_arena as xa

    try:
        tr, suh, svh = tensors["trellis"], tensors["suh"], tensors["svh"]
    except KeyError as exc:
        raise ExpertFormatError(f"{name}: an EXL3 projection needs 'trellis', 'suh' and 'svh' (missing {exc})") from exc
    marks = [m for m in ("mul1", "mcg") if m in tensors]
    try:
        cb = codec.codebook_of_markers(marks) if marks else (_BOOT["codebook"] or "3inst")
        codec.bits_of_trellis(tr)
        return xa.projection(tr, suh, svh, cb)
    except (codec.Exl3CodecError, xa.Exl3ArenaError) as exc:
        raise ExpertFormatError(f"{name}: {exc}") from exc


class _Exl3Ops(ExpertFormatOps):
    # ---- checkpoint -------------------------------------------------------------------------------------------------
    @staticmethod
    def detect(model_dir: str) -> Optional[str]:
        from flliper.srt.model_loader import exl3_dense as xd

        q = xd.quant_config(model_dir) if model_dir else None
        if q is None:
            return None
        set_boot_checkpoint(model_dir)
        bits = _BOOT["bits"]
        ks = sorted({k for kk in bits.values() for k in kk})
        return (f"quantization_config quant_method exl3 {q.get('bits')} bpw codebook {_BOOT['codebook']}: {len(bits)} layers of routed "
                f"experts {_BOOT['geometry'][0]} -> {_BOOT['geometry'][1]} at K {ks}")

    @staticmethod
    def boot_adapter(model_dir: str):
        """formhp-422b-1222: the load adapter of this checkpoint's NAMES and expert KIND -- a Mistral Large 5 checkpoint has two-matrix experts
        (``ML5_ADAPTER``: w13_shards 1, clamped relu^2), every other EXL3 checkpoint the gated ones (None = the entry's own adapter)."""
        from flliper.srt.expfmt.loaders import mxfp4 as _m5

        if _m5.detect_ml5(model_dir, None, None) is not None:
            return ML5_ADAPTER
        return DS41_ADAPTER if ds41_limit(model_dir) is not None else None

    @staticmethod
    def layer_descriptor(fmt, layer, role=None):
        """The descriptor of ``layer`` and ``role`` (gate / up / down; None = gate): the layer's own K and the checkpoint's codebook."""
        k13, k2 = layer_bits(layer)
        r = str(role or "gate").replace("_proj", "")
        k = k2 if r in ("down", "w2") else k13
        return FormatDescriptor("trellis", codec.as_rate(k), 256, "float16", "exl3", codebook=_BOOT["codebook"])

    @staticmethod
    def plan_layer_bytes(fmt, hidden, inter, layer):
        return _slot_bytes(hidden, inter, layer)

    @staticmethod
    def arena_layer_bytes(fmt, hidden, inter):
        return _slot_bytes(hidden, inter, None)

    @staticmethod
    def ckpt_layer_bytes(fmt, hidden, inter, layer=None):
        return _slot_bytes(hidden, inter, layer)

    @staticmethod
    def cpu_layer_bytes(fmt, hidden, inter, layer=None):
        return _slot_bytes(hidden, inter, layer)

    @staticmethod
    def checkpoint_identity(model_dir: str) -> str:
        """The CPU store's checkpoint key: the digest over every shard header (names, shapes, offsets) of the dense-cache identity."""
        from flliper.srt.model_loader import exl3_dense as xd

        return "exl3:" + xd.identity(model_dir)

    @staticmethod
    def owns_projection(proj) -> bool:
        return _is_projection(proj)

    @staticmethod
    def load_projection(model_dir, layer, expert, proj):
        if _BOOT["dir"] is None:
            set_boot_checkpoint(model_dir)
        return EXL3.adapter().read(model_dir, layer, expert, proj)

    @staticmethod
    def projection_from_tensors(tensors: Mapping[str, Any], name: str = ""):
        return _from_tensors(tensors, name)

    @staticmethod
    def native_block(projs):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import block_from_projections

        return block_from_projections(list(projs))

    @staticmethod
    def dequant_projection_float64(proj):
        """float64 [out, in] (a torch ``weight``) of one canonical projection, through the reference codec."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import projection_parts

        tr, suh, svh, cb = projection_parts(proj)
        w = codec.reconstruct_weight(tr.cpu().numpy(), suh.cpu().numpy(), svh.cpu().numpy(), cb, torch_layout=True)
        return torch.from_numpy(w.astype("float64"))

    # ---- GPU arena --------------------------------------------------------------------------------------------------
    @staticmethod
    def marlin_block_from_layer(layer):
        """The tier module of the quantization method ``exl3`` (layers/quantization/exl3.Exl3MoEMethod: ``w13_trellis`` ...) -> an
        arena block of VIEWS (no copy)."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import Exl3ArenaBlock

        try:
            return Exl3ArenaBlock(w13=layer.w13_trellis.data, w2=layer.w2_trellis.data, su13=layer.w13_suh.data, sv13=layer.w13_svh.data,
                                  su2=layer.w2_suh.data, sv2=layer.w2_svh.data,
                                  codebook=str(getattr(layer, "_exl3_codebook", None) or boot_codebook()))
        except AttributeError as exc:
            raise ExpertFormatError(f"not an EXL3 tier module (quantization method exl3): {exc}") from exc

    @staticmethod
    def native_to_marlin(nb, param_dtype=None):
        """The native block IS the arena form; a contiguous copy on the block's device."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import copy_block

        return copy_block(nb)

    @staticmethod
    def marlin_to_projections(block, slot):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import slot_projections

        return slot_projections(block, slot)

    @staticmethod
    def check_arena_block(fmt, block, hidden):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import check_block

        return check_block(block, hidden)

    @staticmethod
    def arena_fields(fmt):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import FIELDS

        return FIELDS

    @staticmethod
    def payload_to_projections(fields):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import payload_to_projections

        return payload_to_projections(fields, boot_codebook())

    @staticmethod
    def arena_precision(fmt):
        """(arith, kernel) for FORMHP-EXPREC / FORMHP-PRECISION: ExLlamaV3 computes fp16 activations against weights decoded to fp16."""
        return "w-trellis a16 (exllamav3)", "exllamav3-exl3-moe"

    @staticmethod
    def owns_arena(block) -> bool:
        from flliper.srt.expfmt.kernel_impl.exl3_arena import Exl3ArenaBlock

        return isinstance(block, Exl3ArenaBlock)

    @staticmethod
    def masked_moe(hidden_states, arena, ids_local, topk_weights, **kw):
        from flliper.srt.expfmt.kernel_impl.exl3_arena import masked_moe

        return masked_moe(hidden_states, arena, ids_local, topk_weights, **kw)

    # no ``slot_buffer`` of its own: a ring / side / peer-cold slot is a CPU row = a uint8 byte run (ExpertFormat.slot_buffer's default).
    # FINDING second boot 21.11.: an override here typed the ``w2`` ring half int16 -> FORMHP-COLDSTREAM FALLBACK (Exl3ArenaError).

    # ---- CPU rows and the swap mover's device converters: the SAME bytes (layout_identity) ---------------------------------
    @staticmethod
    def cpu_row_geometry(layer: int):
        """(gu shape, down shape) of one CPU row of ``layer``: two flat byte runs."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_bytes

        h, i = _geometry()
        gb, db = row_bytes(h, i, *layer_bits(layer))
        return (gb,), (db,)

    @staticmethod
    def cpu_row_shapes(layer: int):
        return _Exl3Ops.cpu_row_geometry(layer)

    @staticmethod
    def cpu_row_reader(model_dir: str):
        """formhp-422b-1222: ``read(layer, expert, gu, down)`` -- the checkpoint's bytes of one expert read STRAIGHT into its placed CPU row (two writable
        byte views), or None when the checkpoint's index does not give the rows. A row is the six fields back to back (``exl3_rows.row_layout``), each a
        tensor of the checkpoint: no tensor object, no page-cache copy beside it (the pages are handed back after each read)."""
        import os

        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_layout
        from flliper.srt.model_loader import exl3_dense as xd

        index = xd.expert_tensor_index(str(model_dir))
        if not index:
            return None
        ups = ("gate", "up") if any(k[2] == "gate" for k in index) else ("up",)
        places = {f: ("gu" if f in ("w13", "su13", "sv13") else "down", part) for f, part in
                  (("w13", "trellis"), ("su13", "suh"), ("sv13", "svh"), ("w2", "trellis"), ("su2", "suh"), ("sv2", "svh"))}
        h, i = _geometry()
        lay = {l: row_layout(h, i, *layer_bits(l)) for l in {k[0] for k in index}}
        fds = {p: os.open(p, os.O_RDONLY) for p in {v[0] for v in index.values()}}

        def read(layer: int, expert: int, gu, down) -> None:
            for f, (row, part) in places.items():
                _r, at, nb = lay[int(layer)][f]
                projs = ups if row == "gu" else ("down",)
                for proj in projs:
                    path, off, n = index[(int(layer), int(expert), proj, part)]
                    if n * len(projs) != nb:
                        raise ExpertFormatError(f"EXL3 layer {layer} expert {expert} {proj}.{part}: {n} B in the checkpoint, the row's field has {nb} B")
                    view, done = (gu if row == "gu" else down)[at:at + n], 0
                    while done < n:
                        got = os.preadv(fds[path], [view[done:]], off + done)
                        if got <= 0:
                            raise ExpertFormatError(f"{path}: short read at {off + done}")
                        done += got
                    os.posix_fadvise(fds[path], off, n, os.POSIX_FADV_DONTNEED)
                    at += n

        def places_of(layer: int, expert: int):
            """[(checkpoint offset, bytes, "gu" / "down", offset in that part of the CPU row)] -- where each tensor of the expert lies in its row."""
            out = []
            for f, (row, part) in places.items():
                at = lay[int(layer)][f][1]
                for proj in (ups if row == "gu" else ("down",)):
                    _path, off, n = index[(int(layer), int(expert), proj, part)]
                    out.append((int(off), int(n), row, int(at)))
                    at += n
            return out

        read.places_of = places_of
        read.close = lambda: [os.close(fd) for fd in fds.values()]
        return read

    #: nemochonk-422b-1223: the zero-copy assist computes this format's host rows with the arena kernel, staged into VRAM a call at a time
    zc_stage = True
    #: ... and a row carries its own scales: nothing about an expert is kept beside it
    zc_row_whole = True

    @staticmethod
    def zc_stage_item(gu_view, down_view) -> int:
        from flliper.srt.expfmt.kernel_impl.exl3_zc import stage_item_bytes

        return stage_item_bytes(gu_view, down_view)

    @staticmethod
    def zc_row_moe(layer, gu_view, down_view, hidden_states, slots, weights, sg=None, su=None, sd=None, stage=None):
        """The CPU rows of ``layer`` through their mapped views (an EXL3 row carries its own scales: sg / su / sd are not its)."""
        from flliper.srt.expfmt.kernel_impl.exl3_zc import row_moe

        h, i = _geometry()
        return row_moe((h, i, *layer_bits(layer), boot_codebook()), gu_view, down_view, hidden_states, slots, weights, stage)

    @staticmethod
    def cpu_row_fields(layer: int):
        """{arena field: ("gu" | "down", byte offset, bytes)} of a CPU row of ``layer`` -- a card's row goes back into RAM by copies at these places."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_layout

        h, i = _geometry()
        return row_layout(h, i, *layer_bits(layer))

    @staticmethod
    def cpu_row_view(layer: int, gu, down, sg=1.0, su=1.0, sd=1.0):
        """The CPU tier's row object over placed bytes of ``layer`` (views, no copy); its expert kind is read off the run's size."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import Exl3CpuRows

        h, i = _geometry()
        k13, k2 = layer_bits(layer)
        return Exl3CpuRows(gu, down, k13, k2, h, i, boot_codebook())

    @staticmethod
    def ggml_from_native(gate, up, down):
        from flliper.srt.expfmt.kernel_impl.exl3_rows import rows_from_projections

        return rows_from_projections(gate, up, down)

    @staticmethod
    def native_from_ggml(e):
        from flliper.srt.expfmt.kernel_impl.exl3_rows import projections_from_rows

        return projections_from_rows(e)

    @staticmethod
    def device_row_key(e):
        """The group key of a CPU row: (K gate/up, K down, hidden, inter) -- one batch of the mover never mixes two row sizes."""
        return (codec.as_rate(e.k13), codec.as_rate(e.k2), int(e.n_embd), int(e.n_ff))

    @staticmethod
    def device_payload_keys(parts):
        """The group key of every payload of ``parts`` (``{field: [tensor per expert]}``) from the fields' own shapes."""
        out = []
        for w13, w2, su13, sv13 in zip(parts["w13"], parts["w2"], parts["su13"], parts["sv13"]):
            out.append((codec.rate_of_words(w13.shape[-1]), codec.rate_of_words(w2.shape[-1]), int(su13.shape[-1]), int(sv13.shape[-1])))
        return out

    @staticmethod
    def device_block_from_fields(st, key):
        """Stacked payload fields ``{field: [n, ...]}`` of ONE key -> the arena block over them (no copy)."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import FIELDS, Exl3ArenaBlock, field_shapes

        k13, k2, h, i = codec.as_rate(key[0]), codec.as_rate(key[1]), int(key[2]), int(key[3])
        shapes = field_shapes(h, i, k13, k2)      # (the boot's expert kind)
        n = int(st["w13"].shape[0])
        return Exl3ArenaBlock(codebook=boot_codebook(), **{f: st[f].reshape((n,) + shapes[f][0]) for f in FIELDS})

    @staticmethod
    def device_rows_to_marlin(gu, down, param_dtype=None, key=None):
        """Stacked CPU rows of ONE key (``gu`` uint8 [n, bytes], ``down`` uint8 [n, bytes], on the conversion device) -> the arena
        block: the same bytes, cut into the six fields."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import block_from_rows

        if key is None:
            raise ExpertFormatError("EXL3 device rows -> arena needs the rows' key (K gate/up, K down, hidden, inter)")
        k13, k2, h, i = codec.as_rate(key[0]), codec.as_rate(key[1]), int(key[2]), int(key[3])
        try:
            return block_from_rows(gu.reshape(int(gu.shape[0]), -1), down.reshape(int(down.shape[0]), -1), h, i, k13, k2, boot_codebook())
        except ValueError as exc:
            raise ExpertFormatError(str(exc)) from exc

    @staticmethod
    def identity_plan(rows, key, device):
        """``ExpertFormat.layout_identity``: the CPU rows ``rows`` (ONE key, n experts) -> the arena payload fields as a byte-copy
        PLAN for the swap engine: ``(fields, copies, zeros)`` -- ``fields`` allocated on ``device`` as :meth:`device_rows_to_marlin`
        hands them out but not filled, ``copies`` = ``[(field, src 'gu' | 'down', src_off, nbytes)]`` per expert, ``zeros`` = [].
        None = not a plan of this format's (rows of another shape / not contiguous uint8 on the CPU): the caller keeps its converter."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import FIELDS, field_shapes
        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_bytes, row_layout

        if not rows or key is None:
            return None
        k13, k2, h, i = codec.as_rate(key[0]), codec.as_rate(key[1]), int(key[2]), int(key[3])
        gb, db = row_bytes(h, i, k13, k2)
        for e in rows:
            if (e.gu.dtype != torch.uint8 or e.down.dtype != torch.uint8 or e.gu.device.type != "cpu" or e.down.device.type != "cpu"
                    or not e.gu.is_contiguous() or not e.down.is_contiguous() or int(e.gu.numel()) != gb or int(e.down.numel()) != db
                    or (codec.as_rate(e.k13), codec.as_rate(e.k2), int(e.n_embd), int(e.n_ff)) != (k13, k2, h, i)):
                return None
        n, dev = len(rows), torch.device(device)
        shapes, lay = field_shapes(h, i, k13, k2), row_layout(h, i, k13, k2)
        fields = {f: torch.empty((n,) + shapes[f][0], dtype=shapes[f][1], device=dev) for f in FIELDS}
        copies = [(f, lay[f][0], lay[f][1], lay[f][2]) for f in FIELDS]
        return fields, copies, []

    @staticmethod
    def device_marlin_to_rows(block, ids=None):
        """Arena block -> stacked ``(gu, down)`` CPU rows on the block's device -- copies of the slots' bytes."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import rows_from_block

        return rows_from_block(block, ids)

    @staticmethod
    def device_slots_to_rows(block, ids):
        """Slots ``ids`` of an arena block -> stacked CPU rows on the block's device; None for a block that is not an EXL3 arena."""
        from flliper.srt.expfmt.kernel_impl.exl3_arena import Exl3ArenaBlock
        from flliper.srt.expfmt.kernel_impl.exl3_rows import rows_from_block

        if not isinstance(block, Exl3ArenaBlock):
            return None
        return rows_from_block(block, list(ids))

    @staticmethod
    def device_row_objects(gu, down, block):
        """The CPU-tier row objects over stacked converted rows."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import row_objects

        return row_objects(gu, down, block.hidden, block.inter, block.k13, block.k2, block.codebook)

    # ---- cold ring ----------------------------------------------------------------------------------------------------
    @staticmethod
    def cold_convert():
        return _cold_identity


def _cold_identity(w13_gate_up, w2, gs13=None, gs2=None, *, layer=None, bits=None, views=False):
    """The cold ring's converter: the ring halves hold CPU rows (``w13_gate_up`` = the ``gu`` rows uint8 [n, bytes], ``w2`` = the
    ``down`` rows) -> an arena block over the same bytes (the six fields cut out; no kernel, no value changed)."""
    from flliper.srt.expfmt.kernel_impl.exl3_rows import block_from_rows

    h, i = _geometry()
    if bits is None:
        if layer is None and len(set(_BOOT["bits"].values())) != 1:
            raise ExpertFormatError("EXL3 cold ring: the layer is needed (the checkpoint's layers differ in bit rate) -- pass layer=")
        bits = layer_bits(layer)
    k13, k2 = bits
    return block_from_rows(w13_gate_up.reshape(int(w13_gate_up.shape[0]), -1), w2.reshape(int(w2.shape[0]), -1), h, i, k13, k2,
                           boot_codebook(), views)


def _cold_views(w13_gate_up, w2, gs13=None, gs2=None, *, layer=None):
    """formhp-422b-1222: the block as VIEWS of the staged rows -- for a partner card's window, whose rows are fresh and never written again while the window
    computes (formhp_peer_cold.stage_copy). The host's ring halves are written again by the next wave: they keep the copy."""
    return _cold_identity(w13_gate_up, w2, gs13, gs2, layer=layer, views=True)


_cold_identity.views = _cold_views  # type: ignore[attr-defined]
_cold_identity.wants_layer = True  # type: ignore[attr-defined]
#: ring rows ARE arena rows: the cold ring may compute a whole layer in ONE arena-kernel call over its ring
_cold_identity.grouped = True  # type: ignore[attr-defined]


def _detect_adapter(model_dir, cfg, hq):
    q = (cfg or {}).get("quantization_config")
    if not isinstance(q, Mapping) and isinstance((cfg or {}).get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    if not isinstance(q, Mapping) or str(q.get("quant_method") or "").lower() != "exl3":
        return None
    return DESCRIPTOR, f"quantization_config quant_method exl3 {q.get('bits')} bpw codebook {q.get('codebook') or '3inst'}"


EXL3 = ExpertFormat(
    "exl3", group=256, has_global_scale=False, ckpt_scale_bytes=2, marlin_scale_bytes=0, marlin_scalar="none",
    arena_kind=ARENA_EXL3, marlin_scale_dtype="float16", zc_wfmt=-1, cpu_kernel_name="exl3-trellis", store_layout="formhp-cpu-exl3-rows/2",
    gpu_layout_kernels=False, exprec_chains=False, fp4_tensor_cores=False,
    layer_params=(("w13", "w13_trellis"), ("w2", "w2_trellis"), ("su13", "w13_suh"), ("sv13", "w13_svh"), ("su2", "w2_suh"),
                  ("sv2", "w2_svh")),
    born_in_place=True, ckpt_suffixes=("trellis", "suh", "svh", "mul1", "mcg"), layout_identity=True, descriptor=DESCRIPTOR)

register_format(EXL3, _Exl3Ops)


def _ml5_exl3_detect(model_dir, cfg, hq):
    from flliper.srt.expfmt.loaders import mxfp4 as _m5

    got = _detect_adapter(model_dir, cfg, hq)
    return None if got is None or _m5.detect_ml5(model_dir, cfg, hq) is None else (got[0], got[1] + ", Mistral Large 5 names (w1 / w2, no gate)")


def _ml5_adapter():
    from flliper.srt.expfmt.loaders.mxfp4 import Ml5Adapter

    class Exl3Ml5Adapter(Ml5Adapter):
        """The 95B's adapter (names by MoE ordinal, no gate, the clamp of params.json) over EXL3's three tensors a projection."""

    return Exl3Ml5Adapter("ml5-exl3", "exl3", _ml5_exl3_detect, ("trellis", "suh", "svh", "mul1"), _from_tensors, w13_shards=1)


# (the general reader FIRST: without a boot the entry's first adapter answers -- the family's one only for the checkpoint ``boot_adapter`` names)
register_adapter(LoadAdapter("exl3-trellis", "exl3", _detect_adapter, ("trellis", "suh", "svh", "mul1", "mcg"), _from_tensors))
ML5_ADAPTER = _ml5_adapter()
register_adapter(ML5_ADAPTER)


#: the activation limit of the DeepSeek-V4.1 checkpoint of this boot (config.json ``swiglu_limit``), read at detection
_DS41 = {"limit": None}
_DS41_NAMES = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def ds41_limit(model_dir: Optional[str]) -> Optional[float]:
    """``swiglu_limit`` of a DeepSeek-V4.1 checkpoint (0.0 = it states none), None = another model. Remembered for the adapter's expert kind."""
    from flliper.srt.formhp_model_geometry import read_config

    cfg = read_config(model_dir) if model_dir else None
    if not cfg or cfg.get("architectures") != ["DeepseekV41ForCausalLM"]:
        return None
    _DS41["limit"] = float(cfg["text_config"].get("swiglu_limit") or 0.0)
    return _DS41["limit"]


def _ds41_detect(model_dir, cfg, hq):
    got = _detect_adapter(model_dir, cfg, hq)
    lim = None if got is None else ds41_limit(model_dir)
    return None if lim is None else (got[0], got[1] + f", DeepSeek-V4.1 names (w1 / w3 / w2), activation limit {lim:g}")


class Exl3Ds41Adapter(LoadAdapter):
    """Gated experts named ``layers.N.ffn.experts.E.w1`` (gate) / ``w3`` (up) / ``w2`` (down) whose activation has a limit."""

    def kernel_words(self) -> dict:
        if _DS41["limit"] is None:
            raise ExpertFormatError("ds41-exl3: the activation limit is read at detection (ds41_limit did not run)")
        return {"activation": "silu", "clamp_limit": float(_DS41["limit"])}

    def expert_keys(self, model_dir: str, layer: int, expert: int, proj: str):
        """``(base name, {suffix: checkpoint key})`` of one projection (a reader with its own shard handles goes through these names)."""
        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        if proj not in _DS41_NAMES:
            raise ValueError(f"unknown expert projection {proj!r}")
        wm, base = checkpoint_weight_map(model_dir), f"layers.{int(layer)}.ffn.experts.{int(expert)}.{_DS41_NAMES[proj]}"
        keys = {s: f"{base}.{s}" for s in self.suffixes}
        gone = [k for k in keys.values() if k not in wm]
        if gone:
            raise KeyError(f"no expert tensor {gone[0]!r} in {model_dir}")
        return base, keys

    def read(self, model_dir: str, layer: int, expert: int, proj: str):
        import os

        from safetensors import safe_open

        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        base, keys = self.expert_keys(model_dir, layer, expert, proj)
        wm, got = checkpoint_weight_map(model_dir), {}
        for suffix, key in keys.items():
            with safe_open(os.path.join(model_dir, wm[key]), framework="pt") as fh:
                got[suffix] = fh.get_tensor(key)
        return self.from_tensors(got, base)


DS41_ADAPTER = Exl3Ds41Adapter("ds41-exl3", "exl3", _ds41_detect, ("trellis", "suh", "svh", "mul1"), _from_tensors)
register_adapter(DS41_ADAPTER)


def _is_exl3(d: FormatDescriptor) -> bool:
    return d.packing == "exl3"


register_kernel(KernelEntry("exllamav3-exl3-moe", "gpu_arena", _is_exl3, (86, 120),
                            note="ExLlamaV3 exl3_moe_coop over pointer tables into the arena rows (kernel_impl/exl3_cuda); K 1..8"))
register_kernel(KernelEntry("exl3-rows-identity", "cold", _is_exl3, note="the cold ring's rows are the arena's bytes"))
register_kernel(KernelEntry("exl3-trellis-rows", "cpu", _is_exl3,
                            note="the checkpoint's trellis rows on the tier engine's external-row contract (kernel_impl/exl3_cpu: decode "
                                 "on the fly, fp32 activations; correct, not yet ExLlamaV3's int8 AVX2 speed)"))
register_kernel(KernelEntry("exl3-zc-arena-rows", "zc", _is_exl3, (86, 120),
                            note="the arena kernel over the mapped host rows, staged into VRAM once a call (kernel_impl/exl3_zc)"))
