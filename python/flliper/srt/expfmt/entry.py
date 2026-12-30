# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the format ENTRY (ExpertFormat) every Form B stage asks, the per-format operations contract
(ExpertFormatOps), the format registry, the boot's process-wide format (detected through the load adapters) and the
helpers that read a format off an arena / a projection / a tier module.
"""

from __future__ import annotations

import abc
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.registry import _ADAPTERS, LoadAdapter, KernelEntry, detect_descriptor, select_kernel

#: the GPU arena kinds; a format's ``arena_kind`` decides which tier call computes its arena (formhp_marlin_grouped.marlin_masked_moe
#: for "marlin"; any other kind is served by the format's own ``ExpertFormatOps.masked_moe``)
ARENA_MARLIN = "marlin"
#: the line's format until a boot sets one
DEFAULT_FORMAT = "nvfp4"
#: entry name -> its ExpertFormatOps (filled by expfmt.formats.* through register_format)
_OPS: Dict[str, Any] = {}
#: name -> entry
FORMATS: Dict[str, "ExpertFormat"] = {}
#: adapter name -> (payload field, tier-module parameter) when the adapter's quant method names the arena differently from the
#: entry's default ``layer_params`` (GPTQ ``w13_qweight`` vs compressed-tensors ``w13_weight_packed``)
_MODULE_PARAMS: Dict[str, Tuple[Tuple[str, str], ...]] = {}
#: the entries that ship with this package (asked after registered foreign formats in detection)
_BUILTIN: set = set()


def marlin_tier_transient_bytes(rows: int, hidden: int, inter: int, top_k: int, act_bytes: int = 2) -> int:
    """formhp-ggufroom-1031: the buffers ONE Marlin tier call allocates for ``rows`` tokens and holds together at its peak
    (``layers/moe/fused_moe_triton/fused_marlin_moe.py``: ``intermediate_cache13`` [rows x k x max(2I, H)] and
    ``intermediate_cache2`` [rows x k x I] in the activation dtype, the output [rows x H] (not in place), the sorted token ids
    [rows x k] int32). A LOWER bound of the call's peak (the align padding per expert block and the allocator's rounding are not
    counted) -- the Form B plan's measured posts (formb12 / formb20, NVFP4) carry this chain; a format with its own tier call is
    priced against it (``formhp_plan.tier_transient_excess_bytes``)."""
    t, h, i, k, a = max(0, int(rows)), int(hidden), int(inter), max(0, int(top_k)), max(1, int(act_bytes))
    return int(t * (k * max(2 * i, h) * a + k * i * a + h * a + k * 4))


@dataclass(frozen=True)
class ExpertFormat:
    name: str
    group: int                 # values per block scale
    has_global_scale: bool     # a per-projection fp32 factor (NVFP4 weight_scale_2)
    ckpt_scale_bytes: int      # bytes of one checkpoint block scale (e4m3 1, fp16 2)
    marlin_scale_bytes: int    # bytes of one Marlin block scale (fp8 1, bf16 2)
    marlin_scalar: str         # sgl_kernel scalar_types name the Marlin call runs with
    # ---- formhp-expfmt-1030: every stage's key ----------------------------------------------------------------------
    #: the GPU arena kind (ARENA_MARLIN for NVFP4 / INT4 g128). The Marlin-named fields above / below (marlin_scalar,
    #: marlin_scale_bytes, marlin_scale_dtype, the gs fields) describe a Marlin arena only; a non-Marlin format (e.g. GGUF with its
    #: own mmq / mmvq kernels) sets its kind and answers every arena question through its ExpertFormatOps
    arena_kind: str = ARENA_MARLIN
    marlin_scale_dtype: str = "float8_e4m3fn"   # torch dtype name of the arena's s13 / s2
    zc_wfmt: int = 0                             # the CPU rows' block format word of the zero-copy assist (formhp_zc.ZC_WFMT_*)
    cpu_kernel_name: str = "w4a16"               # formhp_cpu_nvfp4_avx2 KERNEL_* that decodes this format's ggml blocks
    store_layout: str = "formhp-cpu-ggml-nvfp4/1"  # formhp_cpu_store LAYOUT key of the CPU tier's rows
    gpu_layout_kernels: bool = True              # Triton ggml <-> Marlin + the swap engine's native converters exist
    exprec_chains: bool = True                   # the w4a4 / w4a8 expert chains (formhp_exprec) read this format's codes
    fp4_tensor_cores: bool = True                # PFFP4 (cold ring on the FP4 tensor cores, formhp_pffp4) reads these codes
    #: formhp-ggufident-1031: the CPU-tier row bytes ARE the arena payload bytes (GGUF: one ggml block layout in both, cut by the layer's
    #: own row widths): the swap mover's CPU -> arena leg is then a pure COPY / ZERO plan of the swap engine (``ops.identity_plan``),
    #: no conversion and no Python per expert or field. False = the format converts (NVFP4 Triton, INT4 / grouped device gathers).
    layout_identity: bool = False
    #: (payload field, tier-module parameter) of the Marlin arena after the quant method's repack (formhp_swap_direct moves /
    #: maps exactly these)
    layer_params: Tuple[Tuple[str, str], ...] = (
        ("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"),
        ("gs13", "w13_weight_scale_2"), ("gs2", "w2_weight_scale_2"))
    #: the quant method creates the four big fields as views of the born VMM allocation AND repacks in place (reuse_storage)
    born_in_place: bool = True
    #: formhp-planfmt-1031: MEASURED -- the peers' expert arenas of this format show up as the peer process's RssAnon, byte for byte
    #: (GGUF, formb218: TP1 19.33 GiB = plan expert space 16.79 + 2.5 base). The host-RAM ledger books them only for an entry that
    #: carries this measurement (default False: NVFP4 / INT4 / grouped keep the ledger they had until their own boot measures it)
    peer_arena_rss_anon: bool = False
    #: the checkpoint tensors of ONE expert projection (``<base>.<suffix>``) the format reads
    ckpt_suffixes: Tuple[str, ...] = ("weight", "weight_scale", "weight_scale_2")
    #: THE AXES of this entry (bytes, kernel choice); the entry is the stage implementation for every descriptor its load
    #: adapters produce with these axes
    descriptor: Optional[FormatDescriptor] = None

    # ---- one expert, one layer -----------------------------------------------------------------------------------
    def layer_descriptor(self, layer: Optional[int] = None, role: Optional[str] = None) -> Optional[FormatDescriptor]:
        """The descriptor of ``layer`` and ``role`` (gate / up / down; a mixed checkpoint -- GGUF with per-tensor types, a shard
        boundary inside a layer -- overrides this through its ops' ``layer_descriptor(fmt, layer, role)``); the entry's own when
        the ops has none."""
        fn = getattr(_OPS.get(self.name), "layer_descriptor", None)
        if fn is None or layer is None:
            return self.descriptor
        try:
            return fn(self, layer, role)
        except TypeError:  # an ops written against layer only
            return fn(self, layer)

    def marlin_layer_bytes(self, hidden: int, inter: int, layer: Optional[int] = None) -> int:
        """Bytes ONE expert of ONE layer occupies in a Marlin arena (w13 + w2 + s13 + s2 [+ gs13 + gs2 bf16]). ``layer`` None =
        the maximum over layers (the slot size); a uniform format ignores it. An entry with ``ops.arena_layer_bytes(fmt, h, i)``
        prices its own arena (zero points, act_order, 8 bit ...); else codes x bits + scales (group or per channel) [+ gs]."""
        fn = getattr(_OPS.get(self.name), "arena_layer_bytes", None)
        if fn is not None:
            return int(fn(self, hidden, inter))
        bits = self.marlin_bits
        w = (2 * inter * hidden + hidden * inter) * bits // 8               # codes
        g13 = 1 if self.group < 0 else hidden // self.group                 # scale rows (per channel = 1)
        g2 = 1 if self.group < 0 else inter // self.group
        s = (g13 * 2 * inter + g2 * hidden) * self.marlin_scale_bytes
        g = 2 * 2 if self.has_global_scale else 0                            # bf16 [1] x 2
        return int(w + s + g)

    @property
    def marlin_bits(self) -> int:
        """Code width of the Marlin arena (the descriptor's bits; 4 for a descriptor-less entry)."""
        if self.descriptor is None:
            return 4
        b = self.descriptor.bits
        return int(b) if b == int(b) else b                      # (an EXL3 half step stays 2.5)

    def ckpt_layer_bytes(self, hidden: int, inter: int, layer: Optional[int] = None) -> int:
        """Payload bytes ONE expert of ONE layer holds in the checkpoint (codes + block scales [+ fp32 global scales]),
        without metadata tensors (compressed-tensors ``weight_shape`` I64, ModelOpt ``input_scale`` counted as it
        ships: 3 x fp32). formhp-expfmt-1030: from the descriptor (+ the ModelOpt input_scale the NVFP4 export ships)."""
        fn = getattr(_OPS.get(self.name), "ckpt_layer_bytes", None)
        if fn is not None:  # a format with its own geometry per layer (GGUF types per tensor)
            return int(fn(self, hidden, inter, layer))
        if self.descriptor is not None:
            d = self.layer_descriptor(layer)
            b = 2 * d.ckpt_matrix_bytes(inter, hidden) + d.ckpt_matrix_bytes(hidden, inter)
            return int(b + (3 * 4 if d.packing == "modelopt" else 0))   # ModelOpt input_scale fp32 per projection
        w = (2 * inter * hidden + hidden * inter) // 2
        s = (2 * inter * hidden // self.group + hidden * inter // self.group) * self.ckpt_scale_bytes
        g = (3 + 3) * 4 if self.has_global_scale else 0                      # weight_scale_2 + input_scale per projection
        return int(w + s + g)

    def plan_layer_bytes(self, hidden: int, inter: int, layer: Optional[int] = None) -> int:
        """formhp-planfmt-1031: the bytes ONE expert of ONE layer is BOOKED at on a card (the plan's slot price, BAR1 posts, ring
        blobs, swap payloads): ``ops.plan_layer_bytes(fmt, h, i, layer)`` when the entry prices its own arena (GGUF: the arena
        fields + the types row); else the larger of the checkpoint payload and the Marlin arena slot (never under-books a format
        whose arena holds more than the checkpoint ships: zero points, act_order, 8 bit ...). NVFP4 / INT4 g128 / AWQ g32: the
        checkpoint payload (the arena slot is 20 B smaller / equal) -- the plans of the line stay byte-equal. ``layer`` None = the
        largest layer (the slot size)."""
        fn = getattr(_OPS.get(self.name), "plan_layer_bytes", None)
        if fn is not None:
            return int(fn(self, hidden, inter, layer))
        ck = int(self.ckpt_layer_bytes(hidden, inter, layer))
        if self.arena_kind == ARENA_MARLIN:
            try:
                return max(ck, int(self.marlin_layer_bytes(hidden, inter, layer)))
            except Exception:  # noqa: BLE001 -- an entry whose arena cannot be priced without a block: the checkpoint payload
                return ck
        return ck

    def cpu_layer_bytes(self, hidden: int, inter: int, layer: Optional[int] = None) -> int:
        """formhp-planfmt-1031: the bytes ONE expert of ONE layer holds in the CPU tier (host RAM ledger, cold-tier size): the CPU
        rows as the CPU kernel reads them (``ops.cpu_layer_bytes`` when the entry has it -- GGUF: the checkpoint's own blocks; else
        the block geometry ``cpu_row_geometry`` x the projections' rows) or the checkpoint payload (rows + the per-projection
        factors it ships), whichever is larger. NVFP4: ggml rows 2 764 800 B < payload 2 764 824 B -> the payload (the ledger stays
        byte-equal); INT4 g128 / AWQ g32 (9 % / 8 % more than the payload in 36 / 40-byte blocks per 64 values) -> the rows."""
        fn = getattr(_OPS.get(self.name), "cpu_layer_bytes", None)
        if fn is not None:  # the entry knows its own rows (GGUF: per-layer ggml types) -- exact, no floor
            return int(fn(self, hidden, inter, layer))
        ck = int(self.ckpt_layer_bytes(hidden, inter, layer))
        try:
            _h, _i, bv, bb, _word = self.cpu_row_geometry(hidden, inter)
            rows = (2 * int(inter) * (int(hidden) // int(bv)) + int(hidden) * (int(inter) // int(bv))) * int(bb)
        except Exception:  # noqa: BLE001 -- rows not derivable here: the checkpoint payload
            return ck
        return max(ck, int(rows))

    def prefill_tier_transient_bytes(self, rows: int, hidden: int, inter: int, top_k: int, act_bytes: int = 2) -> int:
        """formhp-ggufroom-1031: the peak bytes ONE prefill tier call of this format holds for ``rows`` tokens (the host tier and
        every cold wave call the format's kernel per sub-chunk of at most ``formhp_exchange.DEFAULT_PREFILL_SUB_CHUNK_ROWS`` rows):
        ``ops.prefill_tier_transient_bytes(fmt, rows, h, i, k, act_bytes)`` when the entry computes its tier call itself (GGUF:
        the llama.cpp chain in fp32), else the Marlin chain (:func:`marlin_tier_transient_bytes` -- NVFP4 / INT4 g128 / every
        entry without its own kernel workspace)."""
        fn = getattr(_OPS.get(self.name), "prefill_tier_transient_bytes", None)
        if fn is not None:
            return int(fn(self, int(rows), int(hidden), int(inter), int(top_k), int(act_bytes)))
        return marlin_tier_transient_bytes(rows, hidden, inter, top_k, act_bytes)

    def slot_buffer(self, role: str, n: int, row_shape: Tuple[int, ...], device: Any = None) -> Any:
        """formhp-ggufpad-1031: a staging stack of ``n`` slots of field ``role`` (``w13`` / ``w2``: one slot = ``row_shape`` uint8 rows) that
        an arena kernel will read -- cold-ring halves, side buffers, peer cold shares. ``ops.slot_buffer(fmt, role, n, row_shape, device)``
        when the entry lays its slots out itself (GGUF: zeroed guard rows behind a slot whose K the llama.cpp MMQ step reads past), else
        ``torch.empty`` -- NVFP4 / INT4 / AWQ / every Marlin entry: the allocation of before, byte for byte."""
        import torch

        fn = getattr(_OPS.get(self.name), "slot_buffer", None)
        if fn is not None:
            return fn(self, str(role), int(n), tuple(int(x) for x in row_shape), device)
        return torch.empty((int(n), *(int(x) for x in row_shape)), dtype=torch.uint8, device=device)

    def prefill_tier_price_key(self) -> Any:
        """formhp-ggufpf-1031: the runtime state :meth:`prefill_tier_transient_bytes` depends on beyond the env (GGUF: the card's
        fused-chain self-test verdict -- the price is the fused chain's only while that chain serves, the old chain's after a FAILED
        verdict). Part of the planner's memo key, so a verdict that changes re-prices the next pass. ``ops.prefill_tier_price_key(fmt)``
        when the entry has it, else None (NVFP4 / every Marlin entry: a constant price)."""
        fn = getattr(_OPS.get(self.name), "prefill_tier_price_key", None)
        return fn(self) if fn is not None else None

    def ggml_row_blocks(self, cols: int, layer: Optional[int] = None) -> int:
        """36-byte blocks of one CPU-tier row of ``cols`` values (64 values per block, both formats)."""
        if cols % 64:
            raise ExpertFormatError(f"CPU-tier rows need cols % 64 == 0, got {cols}")
        if cols % self.group and self.group > 64:
            raise ExpertFormatError(f"{self.name}: cols {cols} is not a multiple of the group {self.group}")
        return cols // 64

    @property
    def is_int4(self) -> bool:
        return self.name == "int4g128"

    # ---- the GPU arena (Marlin) --------------------------------------------------------------------------------------
    @property
    def marlin_fields(self) -> Tuple[str, ...]:
        """The swap payload fields of one arena expert (formhp_swap_cascade.MarlinPayloadCodec), in codec order -- for a Marlin arena
        w13/w2/s13/s2 [+ gs13/gs2]; another arena kind names its own (``ExpertFormatOps.arena_fields``)."""
        if self.arena_kind != ARENA_MARLIN:
            return tuple(_OPS[self.name].arena_fields(self))
        d = self.descriptor
        zp = ("z13", "z2") if (d is not None and d.zp_dtype is not None) else ()
        ao = ("g13idx", "g2idx", "sort13", "sort2") if (d is not None and d.act_order) else ()
        return ("w13", "w2", "s13", "s2") + (("gs13", "gs2") if self.has_global_scale else ()) + zp + ao

    @property
    def ops(self) -> "ExpertFormatOps":
        return _OPS[self.name]

    def marlin_scale_torch_dtype(self):
        import torch

        return getattr(torch, self.marlin_scale_dtype)

    def check_marlin_block(self, block, hidden: int) -> Optional[str]:
        """None when ``block`` is this format's Marlin arena for ``hidden``, else the reason (shapes / dtypes / global
        scale presence) -- the contract the Marlin call checks once per arena (formhp_marlin_grouped._check_arena)."""
        import torch

        if self.arena_kind != ARENA_MARLIN:
            return _OPS[self.name].check_arena_block(self, block, hidden)
        fn = getattr(_OPS.get(self.name), "check_marlin_arena", None)
        if fn is not None:  # an entry with fields beyond the generic rule (zero points, act_order ...) checks its own arena
            return fn(self, block, hidden)

        s = int(block.w13.shape[0])
        if int(block.w13.shape[1]) * 16 != int(hidden):
            return f"arena hidden {int(block.w13.shape[1]) * 16} != hidden_states {hidden}"
        bits = self.marlin_bits
        # gptq_marlin_moe_repack: [E, K/16, N * bits / 2] -> w13 (N = 2I) has I * bits columns, w2 (N = H) H * bits / 2
        h, inter = int(hidden), int(block.w13.shape[2]) // bits
        expect = {
            "w13": (s, h // 16, bits * inter),
            "w2": (s, inter // 16, h * bits // 2),
            "s13": (s, 1 if self.group < 0 else h // self.group, 2 * inter),
            "s2": (s, 1 if self.group < 0 else inter // self.group, h),
        }
        for name, shape in expect.items():
            got = tuple(getattr(block, name).shape)
            if got != shape:
                return f"arena.{name} shape {got} != {shape} (S={s} H={h} I={inter}, format {self.name})"
        for name in ("gs13", "gs2"):
            g = getattr(block, name, None)
            if self.has_global_scale:
                if g is None or tuple(g.shape) != (s, 1):
                    return f"arena.{name} must be [S, 1] for {self.name}, got {None if g is None else tuple(g.shape)}"
            elif g is not None:
                return f"arena.{name} present but format {self.name} has no global scale"
        if block.w13.dtype != torch.int32 or block.w2.dtype != torch.int32:
            return "arena weights must be int32 (Marlin packed)"
        want = self.marlin_scale_torch_dtype()
        if block.s13.dtype != want or block.s2.dtype != want:
            return f"arena block scales must be {self.marlin_scale_dtype} for {self.name}, got {block.s13.dtype}/{block.s2.dtype}"
        return None

    def marlin_block_from_layer(self, layer):
        """The tier module's Marlin arena after its quant method's repack (NVFP4: ModelOpt ``prepare_moe_nvfp4_layer_for_marlin``;
        INT4 g128: compressed-tensors ``CompressedTensorsWNA16MoEMethod._repack_to_marlin``)."""
        return _OPS[self.name].marlin_block_from_layer(layer)

    def native_to_marlin(self, nb, param_dtype=None):
        import torch

        return _OPS[self.name].native_to_marlin(nb, param_dtype or torch.bfloat16)

    def marlin_to_projections(self, block, slot: int):
        """Slot ``slot`` of a Marlin block -> (gate, up, down), each ``(w uint8 [R, C/2], block scale [R, C/group], factor)``."""
        return _OPS[self.name].marlin_to_projections(block, int(slot))

    # ---- the checkpoint / native pivot -------------------------------------------------------------------------------
    def adapter(self) -> "LoadAdapter":
        """The load adapter of THIS boot when it feeds this entry (activate_from_checkpoint), else the entry's first registered
        adapter (tests, tools)."""
        ad = _BOOT_ADAPTER
        if ad is not None and ad.format_name == self.name:
            return ad
        for a in _ADAPTERS.values():
            if a.format_name == self.name:
                return a
        raise ExpertFormatError(f"expert format {self.name}: no load adapter registered")

    def load_projection(self, model_dir: str, layer: int, expert: int, proj: str):
        """ONE expert projection from the checkpoint -> the canonical :class:`Projection` ``(codes uint8 [R, C/2] native,
        block scale [R, C/group] as shipped, factor, ...)`` through the boot's load adapter."""
        return self.adapter().read(model_dir, int(layer), int(expert), proj)

    def projection_from_tensors(self, tensors: Mapping[str, Any], name: str = ""):
        """The checkpoint tensors of one projection (``{suffix: tensor}`` of the adapter's suffixes) -> :class:`Projection`."""
        return self.adapter().from_tensors(tensors, name)

    @property
    def ckpt_tensor_suffixes(self) -> Tuple[str, ...]:
        return self.adapter().suffixes

    def module_params(self) -> Tuple[Tuple[str, str], ...]:
        """(payload field, tier-module parameter) of the arena after the quant method's repack -- the boot's packing decides the
        parameter names (compressed-tensors ``w13_weight_packed``, GPTQ ``w13_qweight``, ModelOpt ``w13_weight``)."""
        ad = _BOOT_ADAPTER
        if ad is not None and ad.format_name == self.name and ad.name in _MODULE_PARAMS:
            return _MODULE_PARAMS[ad.name]
        return self.layer_params

    def stage_kernel(self, stage: str, card_cc: Optional[int] = None) -> "KernelEntry":
        """The kernel library's choice for this entry's descriptor in ``stage`` (FormatStageRefused when there is none)."""
        if self.descriptor is None:
            raise FormatStageRefused(f"expert format {self.name} has no descriptor")
        return select_kernel(stage, self.descriptor, card_cc)

    def native_block(self, projections):
        """Experts as ``[(gate, up, down), ...]`` projections -> the format's native block (input of :meth:`native_to_marlin`)."""
        return _OPS[self.name].native_block(list(projections))

    def dequant_projection_float64(self, proj):
        """float64 [R, C] of one projection (the dense oracle)."""
        return _OPS[self.name].dequant_projection_float64(proj)

    # ---- the CPU tier (ggml 36-byte blocks) --------------------------------------------------------------------------
    def ggml_from_native(self, gate, up, down):
        """-> the CPU tier's row form of one expert (``cpu_kernel_name`` reads it). An entry with ``ops.cpu_rows(fmt, gate, up,
        down)`` builds its own rows (e.g. the parametric grouped kernel computes straight on checkpoint rows); else the ggml
        36-byte block of ``ops.ggml_from_native`` (NVFP4, INT4 g128, GGUF) -- the fallback stays."""
        ops = _OPS[self.name]
        fn = getattr(ops, "cpu_rows", None)
        if fn is not None:
            return fn(self, gate, up, down)
        return ops.ggml_from_native(gate, up, down)

    def cpu_row_geometry(self, hidden: int, inter: int) -> Tuple[int, int, int, int, str]:
        """formhp-expfmt-more-1030: (n_embd, n_ff, values per block, bytes per block, CPU kernel word) of this entry's CPU rows --
        ``ops.cpu_row_block(fmt)`` when the entry has it (grouped-blk rows), else the ggml rows (64 values / 36 bytes) of the built-in
        entries. Per-layer row shapes of the store come from ``ops.cpu_row_geometry(layer)`` (GGUF) or the packed rows themselves; the
        engine sizes rows by the rows' format word (KERNEL_EXT row_bytes) -- one mechanism for every format."""
        fn = getattr(_OPS[self.name], "cpu_row_block", None)   # (values per block, bytes per block, word) of a block-row format
        if fn is not None:
            bv, bb, word = fn(self)
            return int(hidden), int(inter), int(bv), int(bb), str(word)
        return int(hidden), int(inter), 64, 36, str(self.cpu_kernel_name)

    def cpu_rows_from_native(self, gate, up, down, layer: Optional[int] = None):
        """Same as :meth:`ggml_from_native` (the name for formats whose CPU rows are not ggml blocks)."""
        return self.ggml_from_native(gate, up, down)

    def native_from_ggml(self, e):
        """CPU rows -> (gate, up, down) projections (exact inverse of :meth:`ggml_from_native`): ``ops.records_from_cpu_rows(fmt,
        rows)`` when the entry has it, else ``ops.native_from_ggml``."""
        ops = _OPS[self.name]
        fn = getattr(ops, "records_from_cpu_rows", None)
        if fn is not None:
            return fn(self, e)
        return ops.native_from_ggml(e)

    def native_from_cpu_rows(self, e):
        return self.native_from_ggml(e)

    @property
    def device_mover(self) -> bool:
        """The swap mover can convert this format ON the card (ops.device_rows_to_marlin / device_marlin_to_rows) even without
        the NVFP4 Triton layout kernels."""
        ops = _OPS.get(self.name)
        if not (callable(getattr(ops, "device_rows_to_marlin", None)) and callable(getattr(ops, "device_marlin_to_rows", None))):
            return False
        # optional per-entry gate (a parametric entry whose converters need arena fields the mover's view does not hand on)
        ok = getattr(ops, "device_mover_ok", None)
        return True if ok is None else bool(ok(self))

    def cold_convert(self):
        """The cold ring's / prefill stream's ggml -> Marlin converter on the host card:
        ``fn(w13_gate_up [E, 2I, H/64, 36], w2 [E, H, I/64, 36], gs13 [E], gs2 [E]) -> MarlinExpertBlock`` -- wrapped so that every
        call counts as a ``cold`` kernel run of this format on the stack's card (expfmt.counters, formhp-expfmt-1030 4/n)."""
        fn = _OPS[self.name].cold_convert()
        fmt = self

        def counted(w13, w2, *args, **kw):
            from flliper.srt.expfmt import counters as _fxc

            _fxc.count("cold", getattr(w13, "device", None), int(w13.shape[0]), fmt=fmt)
            return fn(w13, w2, *args, **kw)

        counted.__wrapped__ = fn
        counted.__name__ = getattr(fn, "__name__", "cold_convert")
        # formhp-expfmt-more-1030 (merge of 4/n with GGUF 7/n): the cold ring asks the converter for ``wants_layer`` (GGUF's per-layer
        # ggml types) -- the wrapper must carry it, else the layer keyword is silently dropped
        counted.wants_layer = bool(getattr(fn, "wants_layer", False))
        # formhp-coldh2d-1031: ``grouped`` (ring rows = arena rows: the ring computes a layer in ONE call) must cross the wrapper too --
        # without it the production ring (this wrapper) never takes the grouped layer call
        counted.grouped = bool(getattr(fn, "grouped", False))
        # formhp-422b-1222: ``views`` (the block over the staged rows themselves, no copy) crosses the wrapper, counted the same
        fv = getattr(fn, "views", None)
        if callable(fv):
            def counted_views(w13, w2, *args, **kw):
                from flliper.srt.expfmt import counters as _fxc

                _fxc.count("cold", getattr(w13, "device", None), int(w13.shape[0]), fmt=fmt)
                return fv(w13, w2, *args, **kw)

            counted.views = counted_views
        # formhp-coldgroup-nvfp4-1104 (package G): the same for a GROUPED converter that consumes the rows' global scales (NVFP4)
        counted.grouped_scales = bool(getattr(fn, "grouped_scales", False))
        return counted


class ExpertFormatOps(abc.ABC):
    """THE per-format contract (formhp-expfmt-1030). One subclass per expert format; :func:`register_format` adds a new one
    without touching this file. Every Form B stage reaches a format only through these methods (via its :class:`ExpertFormat`):

    checkpoint   detect / load_projection / projection_from_tensors / native_block / dequant_projection_float64
    GPU arena    marlin_block_from_layer (the tier module's arena after its quant method), native_to_marlin,
                 marlin_to_projections, check_arena_block, arena_fields, owns_arena, masked_moe (the tier call)
    CPU tier     ggml_from_native / native_from_ggml (the CPU rows; ExpertFormat.cpu_kernel_name names the kernel that reads them,
                 ExpertFormat.zc_wfmt the zero-copy block word)
    cold ring    cold_convert (CPU rows -> the GPU arena form on the card)
    store        ExpertFormat.store_layout; swap payload = arena_fields; plan bytes = ExpertFormat.ckpt_layer_bytes

    The method names keep "marlin" for the GPU arena form of the two Marlin formats; a non-Marlin arena (``arena_kind`` != "marlin",
    e.g. GGUF super-blocks with mmq / mmvq kernels) returns its own block type from them and serves the tier call in
    :meth:`masked_moe` -- the Marlin call (formhp_marlin_grouped.marlin_masked_moe) hands every non-Marlin arena to it. A
    "projection" is ``(codes, block scales, factor)`` as the checkpoint ships it; a format whose blocks carry more (super-block
    mins, K-quant sub-scales) packs them into the second element -- only its own methods read it."""

    # ---- checkpoint -------------------------------------------------------------------------------------------------
    @staticmethod
    def detect(model_dir: str) -> Optional[str]:
        """Evidence string when ``model_dir`` holds this format (asked for registered formats before the built-in config
        reading); None = not this format."""
        return None

    @staticmethod
    @abc.abstractmethod
    def load_projection(model_dir: str, layer: int, expert: int, proj: str):
        ...

    @staticmethod
    @abc.abstractmethod
    def projection_from_tensors(tensors: Mapping[str, Any], name: str = ""):
        ...

    @staticmethod
    @abc.abstractmethod
    def native_block(projs):
        ...

    @staticmethod
    @abc.abstractmethod
    def dequant_projection_float64(proj):
        ...

    # ---- GPU arena --------------------------------------------------------------------------------------------------
    @staticmethod
    @abc.abstractmethod
    def marlin_block_from_layer(layer):
        ...

    @staticmethod
    @abc.abstractmethod
    def native_to_marlin(nb, param_dtype):
        ...

    @staticmethod
    @abc.abstractmethod
    def marlin_to_projections(block, slot: int):
        ...

    @staticmethod
    def check_arena_block(fmt: "ExpertFormat", block, hidden: int) -> Optional[str]:
        """Non-Marlin arenas only (a Marlin format is checked by ExpertFormat.check_marlin_block)."""
        raise NotImplementedError(f"{fmt.name}: check_arena_block")

    @staticmethod
    def arena_fields(fmt: "ExpertFormat") -> Tuple[str, ...]:
        """Non-Marlin arenas only: the per-expert payload fields of the swap codec (each [E, ...], dim 0 = slot)."""
        raise NotImplementedError(f"{fmt.name}: arena_fields")

    # optional, the swap mover on the card without the NVFP4 Triton kernels: device_rows_to_marlin(gu, down, param_dtype) ->
    # Marlin block, device_marlin_to_rows(block, ids=None) -> (gu, down) row stacks (formhp_swap_cascade.ExpertLayoutMover.fdev).
    # optional, for a PARAMETRIC entry:  entry_for(descriptor) -> ExpertFormat | None  -- the boot's entry for the descriptor
    # its adapter read; it must keep the registered ``name`` (dataclasses.replace(base_entry, descriptor=..., ...)) because every
    # dispatch goes through _OPS[name]. Optional per-layer formats: layer_descriptor(fmt, layer), ckpt_layer_bytes(fmt, h, i, layer).

    @staticmethod
    def owns_arena(block) -> bool:
        """Non-Marlin arenas only: True for a block of this format (format_of_arena)."""
        return False

    @staticmethod
    def masked_moe(hidden_states, arena, ids_local, topk_weights, **kw):
        """Non-Marlin arenas only: the tier call (formhp_marlin_grouped.marlin_masked_moe's contract: lanes with id -1 add 0)."""
        raise NotImplementedError("masked_moe of a non-Marlin arena")

    #: nemochonk-1219 (e29): True = :meth:`zc_row_moe` uses a ``stage`` (``grouped_gpu.GroupedStage``): the zero-copy assist allocates one
    #: per card (booked), else it never does
    zc_stage = False

    #: nemochonk-422b-1225 (FORMHP-RAM-SHARE): True = an expert's row in host RAM is all there is to it, no factor beside it (sg / su / sd): a partner card may compute whatever lies in a row now, and
    #: need not be told when the row gets another expert
    zc_row_whole = False

    @staticmethod
    def zc_row_moe(layer, gu_view, down_view, hidden_states, slots, weights, sg=None, su=None, sd=None, stage=None):
        """formhp-coldh2d-1031: the zero-copy assist through the FORMAT'S OWN kernel over the CPU rows of ``layer`` read in place
        (``gu_view`` / ``down_view``: mapped strided device views of the host rows, slot = CPU row; ``slots`` [T, K] the rows this
        card owns, -1 else; sg / su / sd per-row factor tables or None) -> fp32 [T, H]. A format with a ggml block word
        (``ExpertFormat.zc_wfmt`` >= 0: NVFP4, INT4 g128) runs the dedicated zero-copy kernel instead and never comes here."""
        raise FormatStageRefused("this expert format has no zero-copy row kernel (zc_row_moe)")

    # ---- CPU tier / cold ring -----------------------------------------------------------------------------------------
    @staticmethod
    @abc.abstractmethod
    def ggml_from_native(gate, up, down):
        ...

    @staticmethod
    @abc.abstractmethod
    def native_from_ggml(e):
        ...

    @staticmethod
    @abc.abstractmethod
    def cold_convert() -> Callable:
        ...


def register_format(fmt: ExpertFormat, ops: "ExpertFormatOps", *, replace: bool = False, builtin: bool = False) -> None:
    """Add an expert format (its entry + its operations). Detection asks registered formats' load adapters (registration order);
    ``FLLIPER_FORMHP_EXPERT_FORMAT=<name>`` forces one."""
    if not replace and fmt.name in FORMATS:
        raise ExpertFormatError(f"expert format {fmt.name!r} is already registered")
    if not (isinstance(ops, type) and issubclass(ops, ExpertFormatOps)) and not isinstance(ops, ExpertFormatOps):
        raise ExpertFormatError(f"{fmt.name}: ops must implement ExpertFormatOps")
    FORMATS[fmt.name] = fmt
    _OPS[fmt.name] = ops
    if builtin:
        _BUILTIN.add(fmt.name)


def detect(model_dir: str) -> Tuple[ExpertFormat, str]:
    """(format, evidence) of the checkpoint at ``model_dir`` through the LOAD ADAPTERS (registration order; a format registered
    later -- GGUF files, AWQ, ... -- brings its own); raises ExpertFormatError when no adapter recognises it."""
    fmt, _ad, _d, ev = _detect_full(model_dir)
    return fmt, ev


def _experts_of(model_dir: str) -> str:
    """The folder ``model_dir``'s routed experts lie in (``gguf_layout.experts_source``: a DeepSeek-V4.1 may take them from a GGUF set in another one)."""
    from flliper.srt.layers.moe import gguf_layout

    try:
        return gguf_layout.experts_source(model_dir)
    except gguf_layout.GGUFLayoutError as exc:
        raise ExpertFormatError(str(exc)) from exc


def _detect_full(model_dir: str):
    for name, ops in list(_OPS.items()):  # a registered ops class may detect without an adapter of its own
        if name in _BUILTIN:
            continue
        ev = ops.detect(_experts_of(model_dir))
        if ev:
            _ba = getattr(ops, "boot_adapter", None)   # formhp-422b-1222: the names / the expert kind of THIS checkpoint (EXL3 of two families)
            return FORMATS[name], (_ba(model_dir) if _ba is not None else None), FORMATS[name].descriptor, str(ev)  # detection: the registered entry (no boot yet)
    if not os.path.isdir(model_dir):
        raise ExpertFormatError(f"{model_dir}: not a directory")
    ad, desc, ev = detect_descriptor(model_dir)
    fmt = FORMATS.get(ad.format_name)
    if fmt is None:
        raise ExpertFormatError(f"load adapter {ad.name} names format {ad.format_name!r}, which is not registered")
    entry_for = getattr(_OPS.get(fmt.name), "entry_for", None)
    if entry_for is not None:
        # a PARAMETRIC entry (e.g. "grouped": bits 2-8, any group, zp, act_order) builds the boot's ExpertFormat for the
        # descriptor the adapter read -- no runtime re-registration, no descriptor equality required
        # nemochonk-1219 (e1): the entry's fields that depend on the expert KIND (row form, layout kernels) are derived while the
        # adapter that recognised the checkpoint answers ``current_kind`` -- it becomes the boot adapter only after this returns
        global _BOOT_ADAPTER
        _prev = _BOOT_ADAPTER
        _BOOT_ADAPTER = ad
        try:
            built = entry_for(desc)
        finally:
            _BOOT_ADAPTER = _prev
        if built is None:
            raise ExpertFormatError(f"{model_dir}: entry {fmt.name} does not compute {desc.key} (adapter {ad.name})")
        return built, ad, desc, f"{ev} [adapter {ad.name}, {desc.key}, parametric entry {fmt.name}]"
    if fmt.descriptor is not None and desc != fmt.descriptor and not _entry_accepts(fmt, desc):
        raise ExpertFormatError(f"{model_dir}: adapter {ad.name} read {desc.key}, the entry {fmt.name} computes {fmt.descriptor.key}")
    return fmt, ad, desc, f"{ev} [adapter {ad.name}, {desc.key}]"


def _entry_accepts(fmt: "ExpertFormat", desc: FormatDescriptor) -> bool:
    """An entry computes every descriptor that differs from its own only in the PACKING (the adapter normalised the codes /
    scales into the canonical record already)."""
    d = fmt.descriptor
    return d is not None and (d.number, d.bits, d.group_size, d.second_scale, d.zp_dtype, d.act_order) == (
        desc.number, desc.bits, desc.group_size, desc.second_scale, desc.zp_dtype, desc.act_order)


def from_env_or_checkpoint(model_dir: Optional[str]) -> Tuple[ExpertFormat, str]:
    """``FLLIPER_FORMHP_EXPERT_FORMAT`` = ``auto`` (default: read the checkpoint) | ``nvfp4`` | ``int4g128``. A forced value
    that contradicts a readable checkpoint is refused by name (a wrong slot size would corrupt every arena)."""
    forced = str(os.environ.get("FLLIPER_FORMHP_EXPERT_FORMAT", "auto") or "auto").strip().lower()
    if forced not in ("auto",) + tuple(FORMATS):
        raise ExpertFormatError(f"FLLIPER_FORMHP_EXPERT_FORMAT={forced!r} (auto|{'|'.join(FORMATS)})")
    global _BOOT_ADAPTER
    found: Optional[Tuple[ExpertFormat, str]] = None
    if model_dir:
        try:
            fmt_, ad_, _desc, ev_ = _detect_full(model_dir)
            found = (fmt_, ev_)
            _BOOT_ADAPTER = ad_
        except ExpertFormatError as exc:
            if forced == "auto":
                raise
            found = None
            _ = exc
    if forced == "auto":
        if found is None:
            return FORMATS[DEFAULT_FORMAT], f"no checkpoint dir: the line's default format {DEFAULT_FORMAT}"
        return found
    if found is not None and found[0].name != forced:
        raise ExpertFormatError(f"FLLIPER_FORMHP_EXPERT_FORMAT={forced} but the checkpoint is {found[0].name} ({found[1]})")
    return FORMATS[forced], f"FLLIPER_FORMHP_EXPERT_FORMAT={forced}" + (f" (checkpoint agrees: {found[1]})" if found else "")


_CURRENT: Optional[ExpertFormat] = None
#: the load adapter that recognised this boot's checkpoint (None = the entry's first adapter)
_BOOT_ADAPTER: Optional[LoadAdapter] = None


def set_current(fmt: Optional[ExpertFormat], adapter: Optional[LoadAdapter] = None) -> None:
    """The process-wide format of this boot (set once by the construction, read by the tier kernels); ``adapter`` = the boot's
    load adapter (None keeps the detected one when it feeds ``fmt``, else the entry's first)."""
    global _CURRENT, _BOOT_ADAPTER
    _CURRENT = fmt
    if adapter is not None:
        _BOOT_ADAPTER = adapter
    elif fmt is None or (_BOOT_ADAPTER is not None and _BOOT_ADAPTER.format_name != fmt.name):
        _BOOT_ADAPTER = None


def current_w13_shards() -> int:
    """nemochonk-1219: matrices in the first GEMM of this boot's experts (the boot adapter's ``w13_shards``; 2 before a boot)."""
    return int(getattr(_BOOT_ADAPTER, "w13_shards", 2) or 2)


def current_kernel_words() -> dict:
    """nemochonk-1219: the boot's expert kind as kernel call words (the boot adapter's ``kernel_words``; {} = gated SwiGLU)."""
    fn = getattr(_BOOT_ADAPTER, "kernel_words", None)
    return dict(fn()) if fn is not None else {}


def current_kind():
    """nemochonk-1219 (e1): the boot's :class:`~flliper.srt.expfmt.registry.ExpertKind` (the boot adapter's ``expert_kind``;
    gated SwiGLU before a boot and for every adapter that does not say otherwise) -- what the CPU row kernel, the grouped-blk GPU
    row kernel and the dense oracle compute between the two GEMMs, and how many matrices the first one stacks."""
    from flliper.srt.expfmt.registry import ExpertKind

    fn = getattr(_BOOT_ADAPTER, "expert_kind", None)
    return fn() if fn is not None else ExpertKind()


def current() -> ExpertFormat:
    """The boot's expert format; the line's default (nvfp4) until the construction set it (every pre-1029 caller and test)."""
    return _CURRENT if _CURRENT is not None else FORMATS[DEFAULT_FORMAT]


def told() -> Optional[ExpertFormat]:
    """The boot's expert format, None until the construction set it: for a question whose answer the default would turn round."""
    return _CURRENT


def entry_named(name: str) -> "ExpertFormat":
    """The entry ``name`` -- the BOOT's entry when it carries that name (a parametric entry's per-boot descriptor, entry_for),
    else the registered one. Every lookup of a format by name goes through here."""
    cur = _CURRENT
    if cur is not None and cur.name == name:
        return cur
    if name not in FORMATS:
        raise ExpertFormatError(f"expert format {name!r} is not registered")
    return FORMATS[name]


def has_foreign_arenas() -> bool:
    """True when a registered format brings a non-Marlin arena (the Marlin call then asks :func:`format_of_arena` per call)."""
    return any(f.arena_kind != ARENA_MARLIN for f in FORMATS.values())


def format_of_arena(block) -> ExpertFormat:
    """The format of ANY arena block: a registered non-Marlin format claims its own blocks (``ExpertFormatOps.owns_arena``),
    else the Marlin block's own fields decide (:func:`format_of_marlin_block`)."""
    for name, ops in list(_OPS.items()):
        if name not in _BUILTIN and ops.owns_arena(block):
            return entry_named(name)
    return format_of_marlin_block(block)


def format_of_marlin_block(block) -> ExpertFormat:
    """The format a Marlin block was built in, read from the block itself (scale dtype + global scale presence) -- the
    Marlin call and the arena check need no boot state (unit tests build blocks without one)."""
    if not hasattr(block, "s13"):
        return format_of_arena(block)
    named = getattr(block, "fmt", None)
    if named:  # carried by the builder: never guessed (int8 W8A16 and INT4 both have bf16 scales without gs)
        return entry_named(named)
    sd = str(getattr(block.s13, "dtype", "")).replace("torch.", "")
    has_g = getattr(block, "gs13", None) is not None
    for name in sorted(_BUILTIN):  # the legacy rule covers the two shipped Marlin entries only; any other block names its format
        f = FORMATS[name]
        if f.arena_kind == ARENA_MARLIN and f.marlin_scale_dtype == sd and f.has_global_scale == has_g:
            return f
    raise ExpertFormatError(f"Marlin block with scales {sd} and global scale {'present' if has_g else 'absent'}: "
                            f"no expert format ({', '.join(FORMATS)}) has this arena")


def format_of_projection(proj) -> ExpertFormat:
    """The format of one native projection ``(w uint8 [R, C/2], block scale [R, C/group], factor)``: the group follows
    from the shapes, the scale dtype separates formats of the same group.

    formhp-conform-1031 R10 (Form B = one generic path, formats differ only in their weights): once a boot has set its
    format (:func:`set_current`) THAT format is the answer -- a shape / scale-dtype match is no evidence (an act_order GPTQ, an
    int8, a block-FP8 and an MXFP4 projection all match some other entry's group size). Guessing from the shapes is only for
    callers without a boot format (unit tests, tools)."""
    if _CURRENT is not None:
        return _CURRENT
    for name, ops in list(_OPS.items()):  # formhp-expfmt-gguf-1030: a registered format that recognises its own projections
        own = getattr(ops, "owns_projection", None)
        if name not in _BUILTIN and own is not None and own(proj):
            return FORMATS[name]
    w, sc = proj[0], proj[1]
    cols = int(w.shape[-1]) * 2
    grp = cols // max(1, int(sc.shape[-1]))
    sd = str(sc.dtype).replace("torch.", "")
    for f in FORMATS.values():
        if f.group == grp and (sd == "float8_e4m3fn") == (f.ckpt_scale_bytes == 1):
            return f
    raise ExpertFormatError(f"projection with group {grp} and scales {sd}: no expert format")


def format_of_layer(layer, fmt: Optional[ExpertFormat] = None) -> ExpertFormat:
    """The format of a tier module's expert parameters: ``fmt`` when given, the boot's format when the construction set
    one, else read from the parameters (the entry whose ``layer_params`` the module carries, most parameters first)."""
    if fmt is not None:
        return fmt
    if _CURRENT is not None:
        return _CURRENT
    best = None  # the entry whose tier-module parameters the layer carries (most specific first: most params)
    for f in sorted(FORMATS.values(), key=lambda x: -len(x.layer_params)):
        if all(hasattr(layer, p) for _f, p in f.layer_params):
            best = f
            break
    return best if best is not None else FORMATS[DEFAULT_FORMAT]


#: arena kinds whose kernels were written for experts without an activation limit: each says by itself that it knows one (``KernelEntry.limit``)
_LIMIT_ASKED = ("gguf-block",)


def check_limit(fmt: "ExpertFormat") -> None:
    """A checkpoint whose experts have an activation limit starts with kernels that compute it, or not at all: without it an expert is right as long as no value is beyond the limit, and wrong in silence from there on."""
    kind = current_kind()
    if not float(kind.clamp) > 0.0 or fmt.arena_kind not in _LIMIT_ASKED:
        return
    lacks = [f"{stage}: {k.name}" for stage in ("gpu_arena", "cpu", "zc") for k in [fmt.stage_kernel(stage)] if not k.limit]
    if lacks:
        raise ExpertFormatError(f"this checkpoint's experts have an activation limit of {float(kind.clamp):g} (down(silu(min(gate x, c)) * clip(up x, -c, c))), and these {fmt.name} kernels do not compute one: {'; '.join(lacks)}")


def activate_from_checkpoint(model_dir: Optional[str], log=None) -> ExpertFormat:
    """The construction's one call: detect (or take the forced) format of ``model_dir``, make it the process-wide
    format (:func:`set_current`; every process of the boot calls this with the same checkpoint, so host and peers agree)
    and log it once. Raises :class:`ExpertFormatError` for a checkpoint Form B does not compute."""
    fmt, why = from_env_or_checkpoint(model_dir)
    set_current(fmt)
    check_limit(fmt)
    if log is not None and fmt.descriptor is not None:  # the kernel library's answer per stage (a refusal is named, not hidden)
        from flliper.srt.expfmt.registry import stage_matrix

        log.info("FORMHP-EXPFMT stages %s: %s", fmt.descriptor.key,
                 " ".join(f"{k}={v}" for k, v in stage_matrix({fmt.name: fmt.descriptor})[fmt.name].items()))
    if log is not None and fmt.descriptor is not None and fmt.arena_kind == ARENA_MARLIN \
            and fmt.descriptor.scale_dtype != fmt.marlin_scale_dtype:
        log.info("FORMHP-EXPFMT scales %s->%s (marlin act dtype, the decision 1030: rounded like vLLM / sglang; the CPU tier "
                 "and the zero-copy assist keep the checkpoint's value)", fmt.descriptor.scale_dtype.replace("float", "fp"),
                 fmt.marlin_scale_dtype.replace("bfloat", "bf").replace("float8_e4m3fn", "fp8"))
    if log is not None:
        log.info("FORMHP-EXPFMT format=%s (%s): group %d, global scale %s, Marlin %s scales %s, CPU kernel %s, ZC wfmt %d, "
                 "store %s, GPU layout kernels %s", fmt.name, why, fmt.group, "yes" if fmt.has_global_scale else "no",
                 fmt.marlin_scalar, fmt.marlin_scale_dtype, fmt.cpu_kernel_name, fmt.zc_wfmt, fmt.store_layout,
                 "on" if fmt.gpu_layout_kernels else "off (reference converters)")
    return fmt
