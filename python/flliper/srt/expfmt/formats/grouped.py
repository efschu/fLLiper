# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the PARAMETRIC entry "grouped" -- every group-quantised expert format on one set of stage operations:
int-sym / int-zp (2..8 bit), fp4-e2m1 (MXFP4), fp8-e4m3 (channel / group / block / tensor), any group, act_order.


The load adapters (loaders/awq.py, gptq.py, int8.py, fp8.py, mxfp4.py) read a checkpoint convention into the canonical record and
name the descriptor; :meth:`_GroupedOps.entry_for` builds the boot's ExpertFormat for it (dataclasses.replace of the base entry,
registered name kept -- entry._detect_full). Every stage works on record + descriptor:

    gpu_arena  kernel_impl/marlin_grouped.py   Marlin repack (uint4b8 / uint8b128 / uint4+zp / fp8 / mxfp4), refusal by name otherwise
    cpu        kernel_impl/grouped_cpu.py      ONE parametric AVX2 kernel on the record's codes (dequant on the fly)
    cold       record -> Marlin on the card (the same repack, CUDA ``gptq_marlin_repack``); a descriptor WITHOUT a Marlin instance:
               the grouped-blk rows as they are (identity, the ring computes a layer in one call) through
               kernel_impl/grouped_gpu.py (formhp-coldh2d-1031)
    zc         kernel_impl/grouped_gpu.py over the mapped host rows (formhp-coldh2d-1031; the CPU door's arithmetic)
    store      "formhp-cpu-grouped/<descriptor key>/1"; bytes from the descriptor

Notaus: ``FLLIPER_FORMHP_EXPFMT_GROUPED=0`` -- the entry refuses every descriptor (the boot then refuses the checkpoint by name).
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from flliper.srt.expfmt.loaders.grouped_common import dequant_f64, is_grouped
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.entry import ExpertFormat, ExpertFormatOps, current, register_format
from flliper.srt.expfmt.record import Projection
from flliper.srt.expfmt.registry import KernelEntry, register_kernel, register_refusal

_log = logging.getLogger(__name__)

__all__ = ["GROUPED", "make_entry", "boot_descriptor", "GroupedNativeBlock", "grouped_on"]

_PLACEHOLDER = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")


def grouped_on() -> bool:
    return os.environ.get("FLLIPER_FORMHP_EXPFMT_GROUPED", "1").strip().lower() not in ("0", "off", "false")


def make_entry(d: FormatDescriptor) -> ExpertFormat:
    """The ExpertFormat of descriptor ``d`` (name "grouped"; every field a stage reads derived from the axes)."""
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    if not is_grouped(d):
        raise ExpertFormatError(f"{d.key}: not a group format")
    why = mg.marlin_refusal(d)
    sb = torch.empty(0, dtype=getattr(torch, d.scale_dtype)).element_size()
    params = [("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale")]
    if d.number == "int-zp":
        params += [("z13", "w13_weight_zero_point"), ("z2", "w2_weight_zero_point")]
    return dataclasses.replace(
        GROUPED, group=(d.group_size if d.group_size > 0 else 0), has_global_scale=False, ckpt_scale_bytes=sb,
        marlin_scale_bytes=1 if d.number == "fp4-e2m1" else 2, marlin_scalar="" if why else mg.marlin_scalar(d),
        marlin_scale_dtype="float8_e8m0fnu" if d.number == "fp4-e2m1" else "bfloat16", zc_wfmt=-1, cpu_kernel_name="grouped",
        # formhp-awqway-1031: the 4-bit integer group formats on the NVFP4 way move through the NVFP4 layout kernels (q4w16 rows)
        store_layout=gc.store_layout_wanted(d), gpu_layout_kernels=gc.q4way_wanted(d), exprec_chains=False, fp4_tensor_cores=False,
        # nemochonk-1221 (k47): MXFP4 (fp4-e2m1) is born in place -- its tier scheme (compressed_tensors_w4a16_mxfp4_moe) creates the four big fields as
        # views of the peer's exportable allocation and repacks per expert into the same bytes (reuse_storage); the integer group formats keep
        # the move path they had
        layer_params=tuple(params), born_in_place=(d.number == "fp4-e2m1"), descriptor=d)


def boot_descriptor(hint: str = "") -> FormatDescriptor:
    """The boot's group descriptor (an adapter's ``from_tensors`` without an explicit descriptor reads with it)."""
    cur = current()
    if cur.name == "grouped" and cur.descriptor is not None and cur.descriptor is not _PLACEHOLDER:
        return cur.descriptor
    raise ExpertFormatError(f"no grouped boot format is active ({hint}): pass the descriptor explicitly")


def _desc_of(fmt: Optional[ExpertFormat] = None) -> FormatDescriptor:
    f = fmt if fmt is not None else current()
    if f.name != "grouped" or f.descriptor is None:
        raise ExpertFormatError("the grouped operations need the boot's grouped entry (activate_from_checkpoint)")
    return f.descriptor


@dataclass
class GroupedNativeBlock:
    """The 'native block' of the group entry: the experts' canonical records + the descriptor (input of native_to_marlin)."""

    desc: FormatDescriptor
    experts: List[Tuple[Projection, Projection, Projection]]

    @property
    def hidden(self) -> int:
        return int(self.experts[0][1].codes.shape[1]) * 8 // int(self.desc.bits)   # the up projection (a one-matrix expert has no gate)

    @property
    def inter(self) -> int:
        return int(self.experts[0][1].codes.shape[0])

    @property
    def num_experts(self) -> int:
        return len(self.experts)


class _GroupedOps(ExpertFormatOps):
    """Stage operations of every group descriptor (records + descriptor; kernel_impl/marlin_grouped.py, kernel_impl/grouped_cpu.py)."""

    @staticmethod
    def entry_for(desc: FormatDescriptor) -> Optional[ExpertFormat]:
        if not grouped_on() or not is_grouped(desc):
            return None
        return make_entry(desc)

    # ---- checkpoint ----------------------------------------------------------------------------------------------
    @staticmethod
    def load_projection(model_dir, layer, expert, proj):
        return current().adapter().read(model_dir, layer, expert, proj)

    @staticmethod
    def projection_from_tensors(tensors, name=""):
        return current().adapter().from_tensors(tensors, name)

    @staticmethod
    def native_block(projs):
        return GroupedNativeBlock(_desc_of(), [tuple(p) for p in projs])

    @staticmethod
    def dequant_projection_float64(proj):
        return dequant_f64(_desc_of(), proj)

    # ---- GPU arena -----------------------------------------------------------------------------------------------
    @staticmethod
    def marlin_block_from_layer(layer):
        """The tier module's arena when its quant method left a Marlin form this entry names (``layer_params``); a quant method
        that computes natively (e.g. FP8 on sm_120) leaves no Marlin form -- refused by name, the construction then builds the
        arena from the records (``native_to_marlin``)."""
        from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

        cur = current()
        d = _desc_of(cur)
        names = dict(cur.module_params())
        if not all(hasattr(layer, p) for p in names.values()) or getattr(layer, names["w13"]).dtype != torch.int32:
            raise FormatStageRefused(f"{d.key}: the tier module carries no Marlin arena ({sorted(names.values())}) -- build it from "
                                     "the records (native_to_marlin)")
        get = lambda f: getattr(layer, names[f]).data if f in names else None  # noqa: E731
        ao = d.act_order

        def aux(*cands):   # the act_order tensors: the compressed-tensors module names them ``..._weight_g_idx``, the GPTQ one ``..._g_idx``
            for n in cands:
                v = getattr(layer, n, None)
                if v is not None:
                    return v
            return None

        return MarlinExpertBlock(w13=get("w13"), w2=get("w2"), s13=get("s13"), s2=get("s2"), fmt="grouped",
                                 z13=get("z13"), z2=get("z2"),
                                 g13idx=aux("w13_weight_g_idx", "w13_g_idx") if ao else None,
                                 g2idx=aux("w2_weight_g_idx", "w2_g_idx") if ao else None,
                                 sort13=aux("w13_g_idx_sort_indices") if ao else None,
                                 sort2=aux("w2_g_idx_sort_indices") if ao else None)

    @staticmethod
    def native_to_marlin(nb, param_dtype):
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        return mg.native_to_marlin(nb.desc, nb.experts, param_dtype)

    @staticmethod
    def marlin_to_projections(block, slot):
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        return mg.marlin_to_projections(_desc_of(), block, slot)

    @staticmethod
    def check_marlin_arena(fmt, block, hidden):
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        return mg.check_arena(fmt.descriptor, block, hidden)

    @staticmethod
    def arena_layer_bytes(fmt, hidden, inter):
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        return mg.arena_layer_bytes(fmt.descriptor, hidden, inter)

    @staticmethod
    def plan_layer_bytes(fmt, hidden, inter, layer=None):
        """formhp-planfmt-1031 (conform-1031 R9): what the plan books for ONE expert of ONE layer = the bytes of the arena slot that is
        BUILT -- ``marlin_grouped.arena_layer_bytes`` is the arena's own formula (codes + scales + zero points + the act_order
        ``g_idx`` / ``sort`` int32 rows), equal to ``MarlinExpertBlock.nbytes() / S`` (test_formhp_expfmt_more_marlin_1030). The
        checkpoint payload is NOT the price: gptq desc_act ships 207 872 B and builds 208 896 B per slot, block-FP8 393 312 vs 399 360."""
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        return mg.arena_layer_bytes(fmt.descriptor, hidden, inter)

    @staticmethod
    def cpu_layer_bytes(fmt, hidden, inter, layer=None):
        """formhp-planfmt-1031: the CPU store's grouped-blk rows of ONE expert (``grouped_cpu.cpu_layer_bytes``: 40-byte blocks per 64
        values for a g32 asym AWQ = 8 % more than the payload) -- the host-RAM ledger's bytes of the cold tier."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.cpu_layer_bytes(fmt.descriptor, hidden, inter)

    # ---- CPU tier / cold ring ------------------------------------------------------------------------------------
    @staticmethod
    def cpu_row_block(fmt):
        """(values per block, bytes per block, CPU kernel word) of this entry's grouped-blk CPU rows."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.BLK, gc.geom(fmt.descriptor)[4], "grouped"

    @staticmethod
    def cpu_row_view(layer, gu, down, sg=1.0, su=1.0, sd=1.0):
        """The CPU tier's row object over placed bytes (views, no copy): grouped-blk rows of the boot descriptor (``layer`` unused --
        one geometry for every layer)."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        B = gc.geom(_desc_of())[4]
        if gu.dim() < 2 or down.dim() < 2:
            raise FormatStageRefused("grouped CPU rows need row-shaped views ([rows, bytes] or [rows, blocks, B]), got flat bytes")
        g3 = gu.view(int(gu.shape[0]), -1, B) if gu.dim() != 3 else gu
        d3 = down.view(int(down.shape[0]), -1, B) if down.dim() != 3 else down
        # nemochonk-1219 (e1): the intermediate size is the down rows' K (blocks x 64); the rows of the first GEMM over it say
        # whether gu is [gate; up] or one matrix -- the rows' format word follows (grouped-blk FMT_WORD_1 for one matrix)
        n_ff = int(d3.shape[1]) * gc.BLK
        sh = gc.rows_shards(int(g3.shape[0]), n_ff, "a CPU row view")
        return gc.GroupedCpuRows(g3, d3, int(g3.shape[1]) * gc.BLK, n_ff, float(sg), float(su), float(sd),
                                 gc.word_for_shards(_desc_of(), sh))  # formhp-awqway-1031: the rows' format word (q4w16 or grouped-blk)

    @staticmethod
    def device_row_objects(gu, dn, _block=None):
        """nemochonk-1219 (e1): the CPU-tier row objects over stacked rows a device conversion landed (``gu`` [n, shards * I, H/64, B],
        ``dn`` [n, H, I/64, B]). The rows of a ONE-MATRIX expert carry their own format word and intermediate size (a bare
        ExpertGGML reads n_ff as half the first GEMM's rows)."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        if gc.rows_shards(int(gu.shape[1]), int(dn.shape[-2]) * gc.BLK, "landed rows") == 2:
            # gate + up rows: the plain carriers of before (formhp_swap_cascade._plain_row_objects), byte for byte the old path
            from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

            return [ExpertGGML(gu[b].contiguous(), dn[b].contiguous(), 1.0, 1.0, 1.0) for b in range(int(gu.shape[0]))]
        return [_GroupedOps.cpu_row_view(None, gu[b].contiguous(), dn[b].contiguous()) for b in range(int(gu.shape[0]))]

    @staticmethod
    def cpu_rows(fmt, gate, up, down):
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.cpu_rows(fmt.descriptor, gate, up, down)

    @staticmethod
    def records_from_cpu_rows(fmt, rows):
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.records_from_cpu_rows(rows, fmt.descriptor)

    @staticmethod
    def ggml_from_native(gate, up, down):
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.cpu_rows(_desc_of(), gate, up, down)

    @staticmethod
    def native_from_ggml(e):
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.records_from_cpu_rows(e, _desc_of())

    @staticmethod
    def prefill_tier_transient_bytes(fmt, rows, hidden, inter, top_k, act_bytes=2):
        """formhp-genrest-1031: the bytes ONE prefill tier call of this group descriptor holds for ``rows`` tokens at its peak, counted
        from the call that serves it (a LOWER bound like the Marlin chain's: align padding / allocator rounding come on top).

        * Marlin instance (``marlin_refusal`` None; the host card's arena and the cold ring's converted waves): the Marlin chain
          (``expfmt.entry.marlin_tier_transient_bytes``: cache13, cache2, output, ids -- the state at the end of ``fused_marlin_moe``)
          PLUS, for an ``act_order`` matrix whose group count is > 1 (``marlin_grouped.act_active``: the arena carries g_idx / sort),
          the activation permute buffer ``a_tmp`` the Python wrapper allocates per GEMM (``jit_kernel/moe_wna16_marlin.py``:
          ``torch.empty((size_m * top_k, size_k), a.dtype)``): GEMM1 ``k * H * a`` per token, GEMM2 ``k * I * a``. It lives only while
          its GEMM runs (before ``output`` exists), so the call's peak is the larger of the end state and ``end - H*a + a_tmp``:
          ``max(0, k*H*a - H*a, k*I*a - H*a)`` per token over the Marlin chain. Zero points (``b_zeros``), the int8 / fp8 / mxfp4
          scale and code widths and the MXFP4 ``torch.sum(out=)`` epilog add no buffer: the Marlin chain exactly.
        * no Marlin instance (the cold ring's grouped-blk rows through ``grouped_gpu.masked_moe``): per token ``x.float()`` 4H (a copy
          unless the wire is fp32), the lanes' weights 4k, ``hb`` [T, I] fp32 4I, ``o`` [T, H] fp32 4H, and the cast of ``o`` to the
          activation dtype a*H the ring's call (out_fp32 False) returns while ``o`` is alive."""
        from flliper.srt.expfmt.entry import marlin_tier_transient_bytes
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        d = _desc_of(fmt)
        t, h, i, k, a = max(0, int(rows)), int(hidden), int(inter), max(0, int(top_k)), max(1, int(act_bytes))
        if mg.marlin_refusal(d) is not None:
            xf = 0 if a == 4 else 4 * h
            return int(t * (xf + 4 * k + 4 * i + 4 * h + a * h))
        base = marlin_tier_transient_bytes(t, h, i, k, a)
        a1 = k * h * a if mg.act_active(d, h) else 0
        a2 = k * i * a if mg.act_active(d, i) else 0
        return int(base + t * max(0, a1 - h * a, a2 - h * a))

    # ---- the swap mover's device converters (formhp_swap_cascade.ExpertLayoutMover.fdev: one batch per call) ----------
    @staticmethod
    def device_mover_ok(fmt) -> bool:
        """The card-side converters for this descriptor. formhp-generic-1031: ExpertLayoutMover._fdev_marlin_to_rows now hands
        device_marlin_to_rows every payload field (zero points, act_order indices) and the boot format, so int-zp and act_order
        descriptors take the card converters too (the conformance gate's mover_card stage checks them bit for bit)."""
        return fmt.descriptor is not None

    @staticmethod
    def device_rows_to_marlin(gu, down, param_dtype=None):
        """Stacked grouped-blk CPU rows ``gu [n, 2I, H/64, B]`` / ``down [n, H, I/64, B]`` (on the conversion device) -> the arena
        block of the batch, built ON that device: the rows are re-laid into records by views / gathers (codes, scales, zeros and
        the act_order g_idx exactly as the rows carry them) and repacked in one pass -- the same operations, in the same order, as
        the per-expert reference (records_from_cpu_rows + native_to_marlin), hence the same bytes."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
        from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb

        d = _desc_of()
        if mgb.batch_on():
            # formhp-grpconv-1031: the whole batch in a fixed number of launches (one K-stacked gptq_marlin_repack per
            # projection), bit-equal to the per-expert reference below (test_formhp_grpconv_1031, fdev_selfcheck on the card)
            try:
                return mgb.rows_to_marlin(d, gu, down, param_dtype or torch.bfloat16, validate=True)
            except mgb.BatchOverBudget as e:
                # formhp-chunkfit-1031 UP CAP: one expert's rows -> arena transient does not fit the card -- the per-expert
                # reference below runs (named), as marlin_to_rows' M2 fallback
                _log.warning("formhp-chunkfit-1031 GRPCONV-UP-OVER-BUDGET: %s -> per-expert reference path (device_rows_to_marlin)", e)
        return mg.native_to_marlin(d, _records_of_rows(d, gu, down), param_dtype or torch.bfloat16, device=gu.device)

    @staticmethod
    def device_convert_peak_bytes(direction, n, payload_bytes):
        """formhp-chunkfit-1031 FORMAT HOOK (``formhp_kv_elastic.mover_peak_bytes``): the card bytes one mover batch of ``n`` experts
        holds at its peak through these device converters -- ``"up"`` rows -> arena (the async fill), ``"down"`` arena -> rows
        (KV-AHEAD copy-down, a grow's conversion), counted from the batched converters (``marlin_grouped_batch.convert_peak_bytes``)
        at the boot geometry. None with the per-expert reference path (FLLIPER_FORMHP_GRPCONV_BATCH=0): the old factors hold."""
        from flliper.srt import formhp_model_geometry as _fmg
        from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb

        if not mgb.batch_on():
            return None
        g = _fmg.boot_geometry()
        return mgb.convert_peak_bytes(_desc_of(), str(direction), int(n), int(g.hidden), int(g.moe_intermediate), int(payload_bytes))

    @staticmethod
    def device_marlin_to_rows(block, ids=None):
        """Arena block (or the mover's view of one) -> stacked ``(gu, down)`` grouped-blk rows on the block's device, slot by slot
        through the arena's exact inverse (marlin_grouped.marlin_to_projections) -- refused by name where the arena does not keep
        the checkpoint's values (scale rounding) or lacks a field the descriptor needs (zero points / act_order sort)."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        d = _desc_of()
        if d.number == "int-zp" and getattr(block, "z13", None) is None:
            raise FormatStageRefused(f"{d.key}: the arena view carries no zero points (z13 / z2) -- no exact CPU rows from it")
        if d.act_order and getattr(block, "sort13", None) is None:
            raise FormatStageRefused(f"{d.key}: the arena view carries no act_order permutation (g13idx / sort13) -- no exact "
                                     "CPU rows from it")
        from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb

        if mgb.batch_on():
            # formhp-grpconv-1031: the exact inverse in batched torch on the arena's device (boot dkrnfawq: the per-slot host
            # path below landed card -> CPU at 0.01 GB/s, down_host_to_cpu 7x/294.9MB/31550.8ms)
            try:
                return mgb.marlin_to_rows(d, block, ids)
            except mgb.BatchOverBudget as e:
                # formhp-reviewm-1031: one expert's batched peak does not fit the card -- the per-slot reference (host side) runs
                _log.warning("formhp-reviewm-1031 GRPCONV-BATCH-OVER-BUDGET: %s -> per-expert reference path (device_marlin_to_rows)", e)
        slots = list(range(int(block.w13.shape[0]))) if ids is None else [int(x) for x in ids]
        dev = block.w13.device
        gus, dns = [], []
        for sl in slots:
            r = gc.cpu_rows(d, *mg.marlin_to_projections(d, block, sl))   # (None, up, down) for a one-matrix arena
            gus.append(r.gu)
            dns.append(r.down)
        return torch.stack(gus).to(dev), torch.stack(dns).to(dev)

    @staticmethod
    def owns_arena(block) -> bool:
        """formhp-coldh2d-1031: the grouped-blk stacks of the cold ring / the zero-copy assist (the Marlin arenas are Marlin blocks)."""
        from flliper.srt.expfmt.kernel_impl.grouped_gpu import GroupedBlkBlock

        return isinstance(block, GroupedBlkBlock)

    @staticmethod
    def masked_moe(hidden_states, arena, ids_local, topk_weights, **kw):
        from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

        return gg.masked_moe(hidden_states, arena, ids_local, topk_weights, **kw)

    zc_stage = True   # nemochonk-1219 (e29): zc_row_moe stages a call's rows (grouped_gpu.GroupedStage)

    @staticmethod
    def zc_row_moe(layer, gu_view, down_view, hidden_states, slots, weights, sg=None, su=None, sd=None, stage=None):
        """formhp-coldh2d-1031: the zero-copy assist's call -- the CPU rows of ``layer`` through their mapped strided views
        (``gu_view`` [R, 2I, H/64, B], ``down_view`` [R, H, I/64, B]), ``slots`` = CPU row ids the card owns (-1 else) -> fp32 [T, H].
        nemochonk-1219 (e29): ``stage`` = the card's ``grouped_gpu.GroupedStage`` (each row read once a call, in wide loads)."""
        from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

        blk = gg.GroupedBlkBlock(gu_view, down_view, _desc_of(), sg, su, sd)
        return gg.masked_moe(hidden_states, blk, slots, weights, out_fp32=True, stage=stage)

    @staticmethod
    def cold_convert():
        """The cold ring's converter on the card (formhp_cold_stream contract): ``fn(w13 [n, 2I, H/64, B], w2 [n, H, I/64, B],
        gs13 [n], gs2 [n]) -> MarlinExpertBlock`` -- the grouped-blk rows are re-laid into records ON THE CARD (torch views and
        gathers, no host round trip) and repacked by the CUDA ``gptq_marlin_repack``; gs13 / gs2 carry the second-level factors."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
        from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

        d0 = current().descriptor if current().name == "grouped" else None
        if d0 is not None and gc.q4way_active(d0):
            # formhp-awqway-1031: the NVFP4 way -- the ring halves hold q4w16 rows, the layout kernels convert a whole wave in a fixed
            # number of launches (codes, scales, zero points per tensor), as NVFP4's ggml_gate_up_to_marlin_gpu
            from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx

            geom = kx.q4_geom_of(d0)

            def q4_convert(w13, w2, gs13=None, gs2=None, param_dtype=torch.bfloat16):
                if getattr(w13, "device", torch.device("cpu")).type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
                    # rows on the host without the Triton interpreter (tools, CPU tests): the exact reference -- the ring is a card's
                    ex = [(gc.q4_projection_from_blocks(d0, w13[e, : int(w13.shape[1]) // 2], validate=False),
                           gc.q4_projection_from_blocks(d0, w13[e, int(w13.shape[1]) // 2:], validate=False),
                           gc.q4_projection_from_blocks(d0, w2[e], validate=False)) for e in range(int(w13.shape[0]))]
                    return mg.native_to_marlin(d0, ex, param_dtype, device=w13.device, validate=False)
                return kx.q4_gate_up_to_marlin_gpu(w13, w2, gs13, gs2, param_dtype, geom)

            q4_convert.q4w16 = True
            return q4_convert
        if d0 is not None and mg.marlin_refusal(d0) is not None:
            # formhp-coldh2d-1031: no Marlin instance -> the ring rows ARE the computed form (grouped-blk), one call per layer
            from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

            def identity(w13, w2, gs13=None, gs2=None):
                return gg.GroupedBlkBlock(w13, w2, d0)

            identity.grouped = True
            return identity

        def convert(w13, w2, gs13=None, gs2=None, param_dtype=torch.bfloat16):
            d = _desc_of()   # the group formats carry no second level on the CPU rows (grouped_cpu.cpu_refusal): factors 1.0
            return mg.native_to_marlin(d, _records_of_rows(d, w13, w2, validate=False), param_dtype, device=w13.device, validate=False)

        from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb

        if not mgb.batch_on():
            return convert
        state = {"checked": False, "ok": True}

        def convert_batched(w13, w2, gs13=None, gs2=None, param_dtype=torch.bfloat16):
            # formhp-grpconv-1031: ONE pass over the wave (boot dkrnfawq: the per-expert loop ``convert`` cost 1.4 ms per expert,
            # cold_convert_ms=5146.6 for 3662 experts; NVFP4's ggml_gate_up_to_marlin_gpu 0.014 ms) -- the group formats carry no
            # second level on the CPU rows (grouped_cpu.cpu_refusal), gs13 / gs2 are unused like in ``convert``
            if not state["ok"]:
                return convert(w13, w2, gs13, gs2, param_dtype)
            try:
                mb = mgb.rows_to_marlin(_desc_of(), w13, w2, param_dtype, validate=False)
            except mgb.BatchOverBudget as e:  # formhp-chunkfit-1031 UP CAP: named per-expert fallback for this wave
                _log.warning("formhp-chunkfit-1031 GRPCONV-UP-OVER-BUDGET: %s -> per-expert reference path (cold wave)", e)
                return convert(w13, w2, gs13, gs2, param_dtype)
            if not state["checked"] and getattr(w13, "device", torch.device("cpu")).type == "cuda":
                # the first wave on the card: the batch (K-stacked repack) against the per-expert reference on its first two
                # experts, byte for byte -- a mismatch puts the ring on the reference converter by name (exact, slow)
                state["checked"] = True
                k = min(2, int(w13.shape[0]))
                ref = convert(w13[:k], w2[:k], None, None, param_dtype)
                bad = [f for f in ref.fields() if getattr(mb, f) is None or not torch.equal(
                    getattr(mb, f)[:k].contiguous().view(torch.uint8), getattr(ref, f).contiguous().view(torch.uint8))]
                if bad:
                    state["ok"] = False
                    _log.error("FORMHP-EXPFMT grpconv self-check FAILED on %s: batched cold converter fields %s differ from the "
                               "per-expert reference -- the cold ring converts per expert (exact, slow)", w13.device, bad)
                    return ref if k == int(w13.shape[0]) else convert(w13, w2, gs13, gs2, param_dtype)
                _log.info("FORMHP-EXPFMT grpconv self-check ok on %s: batched cold converter == per-expert reference on %d "
                          "expert(s) of a %d-expert wave (%s)", w13.device, k, int(w13.shape[0]), _desc_of().key)
            return mb

        return convert_batched


def _records_of_rows(d: FormatDescriptor, gu, down, validate: bool = True) -> List[Tuple[Optional[Projection], Projection, Projection]]:
    """Stacked CPU rows ``gu [n, shards * I, H/64, B]`` / ``down [n, H, I/64, B]`` (any device) -> the experts' records, the reference
    way (one expert at a time). nemochonk-1219 (e1): ``shards`` read off the rows (the down rows' K is I) -- (gate, up, down) for
    [gate; up] rows, (None, up, down) for the rows of a one-matrix expert."""
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    B = gc.geom(d)[4]
    n, rows13 = int(gu.shape[0]), int(gu.shape[1])
    g3 = gu.reshape(n, rows13, -1, B)
    d3 = down.reshape(n, int(down.shape[1]), -1, B)
    i = int(d3.shape[2]) * gc.BLK
    if gc.rows_shards(rows13, i, "a row batch") == 1:
        return [(None, gc._projection_from_grouped_blk(d, g3[e], validate=validate, name="up"),
                 gc._projection_from_grouped_blk(d, d3[e], validate=validate, name="down")) for e in range(n)]
    return [(gc.projection_from_blocks(d, g3[e, :i], validate=validate, name="gate"),
             gc.projection_from_blocks(d, g3[e, i:], validate=validate, name="up"),
             gc.projection_from_blocks(d, d3[e], validate=validate, name="down")) for e in range(n)]


GROUPED = ExpertFormat("grouped", group=32, has_global_scale=False, ckpt_scale_bytes=2, marlin_scale_bytes=2, marlin_scalar="uint4",
                       marlin_scale_dtype="bfloat16", zc_wfmt=-1, cpu_kernel_name="grouped",
                       store_layout="formhp-cpu-grouped/placeholder/1", gpu_layout_kernels=False, exprec_chains=False,
                       fp4_tensor_cores=False, layer_params=(("w13", "w13_weight"), ("w2", "w2_weight"), ("s13", "w13_weight_scale"),
                                                             ("s2", "w2_weight_scale")),
                       born_in_place=False, ckpt_suffixes=(), descriptor=_PLACEHOLDER)
register_format(GROUPED, _GroupedOps, replace=True)


def _marlin_ok(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    return is_grouped(d) and grouped_on() and mg.marlin_refusal(d) is None


def _cpu_ok(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    return is_grouped(d) and grouped_on() and gc.cpu_refusal(d) is None


def _q4way_ok(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    return is_grouped(d) and grouped_on() and gc.q4way_wanted(d) and _marlin_ok(d)


# formhp-awqway-1031: the 4-bit integer group formats on the NVFP4 way -- registered FIRST (the stage takes the first kernel that fits);
# FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 leaves the grouped-blk kernels below
register_kernel(KernelEntry("avx2-w4a16-q4w16", "cpu", _q4way_ok,
                            note="layers/moe/csrc/formhp_nvfp4_avx2.cpp: the NVFP4 W4A16 driver, DecQ4 on q4w16 rows (format word bit 25)"))
register_kernel(KernelEntry("triton-q4w16-to-marlin", "cold", _q4way_ok, (86, 120),
                            note="the NVFP4 layout kernels with SCALE_Q4 (codes + scales + zero points of a wave, one launch)"))
register_kernel(KernelEntry("triton-grouped-q4w16-zc", "zc", _q4way_ok, (86, 120),
                            note="the mapped host q4w16 rows through kernel_impl/grouped_gpu.py (the CPU door's arithmetic)"))
register_kernel(KernelEntry("marlin-grouped", "gpu_arena", _marlin_ok, (86, 120),
                            note="fused_marlin_moe uint4b8 / uint8b128 / uint4+zp / float8_e4m3fn / float4_e2m1f(e8m0) "
                                 "(kernel_impl/marlin_grouped.py)"))
register_kernel(KernelEntry("avx2-grouped", "cpu", _cpu_ok,
                            note="layers/moe/csrc/formhp_grouped_cpu.cpp: one parametric W*A16 kernel, dequant on the fly"))
register_kernel(KernelEntry("cuda-grouped-to-marlin", "cold", _marlin_ok, (86, 120),
                            note="the CPU rows of a whole wave -> ONE K-stacked gptq_marlin_repack per projection on the card "
                                 "(kernel_impl/marlin_grouped_batch.py; FLLIPER_FORMHP_GRPCONV_BATCH=0: per expert)"))


def _gpu_rows_ok(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

    return is_grouped(d) and grouped_on() and gg.grouped_gpu_refusal(d) is None


# formhp-coldh2d-1031 (a stage refusing a format is a defect): the grouped-blk GPU row kernel serves the cold ring of
# every descriptor Marlin has no instance for, and the zero-copy assist of every group descriptor (it reads the CPU rows)
register_kernel(KernelEntry("triton-grouped-blk-rows", "cold", lambda d: _marlin_no(d) and _gpu_rows_ok(d), (86, 120),
                            note="the grouped-blk ring rows as they are, one call per layer (kernel_impl/grouped_gpu.py)"))
register_kernel(KernelEntry("triton-grouped-blk-zc", "zc", _gpu_rows_ok, (86, 120),
                            note="the mapped host grouped-blk rows through kernel_impl/grouped_gpu.py (the CPU door's arithmetic)"))

def _marlin_no(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    return is_grouped(d) and (not grouped_on() or mg.marlin_refusal(d) is not None)


def _cpu_no(d: FormatDescriptor) -> bool:
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    return is_grouped(d) and (not grouped_on() or gc.cpu_refusal(d) is not None)


# every stage answers every group descriptor: a kernel above, or an explicit refusal here (registry.stage_matrix)
register_refusal("gpu_arena", _marlin_no, "no Marlin instance for this group descriptor (marlin_grouped.marlin_refusal names why) or "
                 "FLLIPER_FORMHP_EXPFMT_GROUPED=0", name="refuse-gpu-grouped")
register_refusal("cold", lambda d: _marlin_no(d) and not _gpu_rows_ok(d),
                 "no Marlin instance and no grouped-blk GPU rows (grouped_gpu.grouped_gpu_refusal names why: the CPU stage refuses the "
                 "descriptor, or FLLIPER_FORMHP_GROUPED_GPU=0)", name="refuse-cold-grouped")
register_refusal("cpu", _cpu_no, "the grouped CPU kernel does not take this descriptor (grouped_cpu.cpu_refusal names why) or Notaus",
                 name="refuse-cpu-grouped")
register_refusal("zc", lambda d: is_grouped(d) and not _gpu_rows_ok(d),
                 "no grouped-blk CPU rows to read (the CPU stage refuses the descriptor) or FLLIPER_FORMHP_GROUPED_GPU=0",
                 name="refuse-zc-grouped")

# the load adapters (registration order = detection order, after the built-in NVFP4 / INT4 g128 adapters)
from flliper.srt.expfmt.loaders import awq as _awq  # noqa: E402,F401
from flliper.srt.expfmt.loaders import gptq_family as _gptq  # noqa: E402,F401
from flliper.srt.expfmt.loaders import int8 as _int8  # noqa: E402,F401
from flliper.srt.expfmt.loaders import fp8 as _fp8  # noqa: E402,F401
from flliper.srt.expfmt.loaders import mxfp4 as _mxfp4  # noqa: E402,F401
