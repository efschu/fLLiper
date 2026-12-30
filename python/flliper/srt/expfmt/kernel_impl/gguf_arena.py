# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the GPU arena of a GGUF format ("gguf-block") and its tier call.

The arena holds the checkpoint's ggml block rows unchanged (codebook formats such as IQ3_S / IQ4_NL / IQ4_XS cannot become a
Marlin arena without requantising): per slot ``w13`` uint8 [2I, rb] = gate rows then up rows (one ggml type for both, the
layout of llama.cpp's fused ``ffn_gate_up_exps`` and of Form A's ``w13_qweight``) and ``w2`` uint8 [H, rb_d]; a layer whose gate
and up types differ keeps ``w1`` / ``w3`` separately. The types ride on the block (``t1`` / ``t3`` / ``t2``).

Tier call (``masked_moe``, the contract of formhp_marlin_grouped.marlin_masked_moe: lanes with id -1 add exactly 0):

* ``FLLIPER_FORMHP_GGUF_ARITH=llama`` (default): the
  llama.cpp CUDA kernels of this tree -- Form A's tuned dispatcher ``layers/quantization/gguf.fused_moe_gguf`` (vendored llama.cpp
  mmvq ``ggml_moe_a8_vec`` for small batches, mmq ``ggml_moe_a8`` for K / legacy types, the IQ-MMQ JIT of PR #36122 (G6) for
  IQ types at M >= 128, the G12 IQ3_S grid guard): activations quantised to q8_1 per 32 values exactly as llama.cpp does.
  Dead lanes go to slot 0 with weight +0.0 (the Marlin old chain's ``safe_ids``).
* ``a16`` (measurement switch only): llama.cpp's CUDA dequantisers (``ggml_dequantize``) into fp32 for the routed slots + an fp32
  GEMM -- the weights exactly as ggml decodes them, no activation quantisation. Eager only (the slot set is read on the host);
  inside a CUDA-graph capture it refuses by name.

``FLLIPER_FORMHP_GGUF_FUSE`` (default on, formhp-ggufops-1031, kernel_impl/gguf_fuse.py): the ~50 small torch kernels around the GEMMs of one
tier call (routing prep, alignment sanitiser, lane ``where``s, SwiGLU, the weighted sum over K, the tail's scale / add / cast) run as four Triton
launches with the same IEEE arithmetic (bit-identical, proven on the card by the load-time self-test, old chain otherwise).

Fremdprojekte: llama.cpp CUDA GGUF kernels (MIT) as vendored in sgl-kernel (csrc/quantization/gguf, Apache-2.0 wrapper) and
PR #36122 (jit_kernel/gguf_iq_mmq); Form A's dispatcher fused_moe_gguf (this tree).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch

__all__ = ["GgufArenaBlock", "arena_fields", "check_block", "block_from_projections", "slot_projections", "write_slot",
           "masked_moe", "arith", "GgufArenaError", "prepare_types", "payload_to_projections", "types_tensor", "row_pad_on",
           "guard_rows", "alloc_slots", "tag_slot_guard", "slot_guard_bytes", "guard_rows_of", "slot_rows_full", "zero_slot_guards"]


class GgufArenaError(ValueError):
    pass


@dataclass
class GgufArenaBlock:
    """S experts of one layer in the checkpoint's ggml blocks (see the module doc)."""

    w2: torch.Tensor
    t1: int
    t3: int
    t2: int
    w13: Optional[torch.Tensor] = None
    w1: Optional[torch.Tensor] = None
    w3: Optional[torch.Tensor] = None
    #: int32 [S, 3] -- the (gate, up, down) ggml types of every slot: the swap payload carries its own types, so a payload moved
    #: between tiers / cards / the CPU rows becomes projections again without asking which layer it came from
    tt: Optional[torch.Tensor] = None
    fmt: str = "gguf"
    #: duck-typing of the Marlin block for the swap's payload helpers (a GGUF arena has no global scales)
    gs13_f32 = None
    gs2_f32 = None

    def __post_init__(self):
        if self.tt is None:
            self.tt = types_tensor(self.t1, self.t3, self.t2, self.num_experts, self.w2.device)

    @property
    def num_experts(self) -> int:
        return int(self.w2.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.w2.shape[1])

    @property
    def inter(self) -> int:
        return int(self.w13.shape[1]) // 2 if self.w13 is not None else int(self.w1.shape[1])

    def fields(self) -> Tuple[str, ...]:
        return arena_fields(self.t1, self.t3, split=self.w13 is None) + ("tt",)

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f) for f in self.fields())

    @property
    def nbytes(self) -> int:
        # tt is int32: bytes, not elements; formhp-ggufpad-1031: a guarded field holds its zeroed guard behind every slot too
        return int(sum(t.numel() * t.element_size() + (int(t.shape[0]) * slot_guard_bytes(t) if t.dim() == 3 else 0)
                       for t in self.tensors()))


def types_tensor(t1: int, t3: int, t2: int, n: int, device=None) -> torch.Tensor:
    return torch.tensor([[int(t1), int(t3), int(t2)]], dtype=torch.int32).expand(int(n), 3).contiguous().to(device)


def arena_fields(t1: int, t3: int, split: bool = False) -> Tuple[str, ...]:
    """The per-slot payload fields (swap codec order): ``w13, w2`` when gate and up share a type, else ``w1, w3, w2``."""
    return ("w13", "w2") if int(t1) == int(t3) and not split else ("w1", "w3", "w2")


def _rb(t: int, cols: int) -> int:
    from flliper.srt.expfmt.formats.gguf_types import row_bytes

    return row_bytes(t, cols)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-ggufpad-1031: the slot guard -- zeroed rows behind every slot of a field whose K the llama.cpp MoE MMQ reads past
# ---------------------------------------------------------------------------------------------------------------------
#: storage attribute (UntypedStorage objects keep Python attributes for their lifetime and are shared by every view: a param's
#: ``.data``, ``w[:n]``, ``w[s]``) -- (slot stride bytes, guard bytes, byte offset of slot 0 in the storage). A copy / clone /
#: re-allocation has a storage without it -> 0 guard -> the call keeps the old kernel (fail-safe, never a false guarantee).
_GUARD_ATTR = "_formhp_slot_guard"


def row_pad_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_ROW_PAD`` (default on, formhp-ggufpad-1031): GGUF fields whose K is no whole number of the llama.cpp MMQ K
    step (256 values) carry zeroed guard rows behind every slot, so their prefill GEMM (the NF down projection, K = I = 640) takes
    llama.cpp's MoE MMQ. 0 = no guard (the layout of before: such a field keeps the old dp4a kernel)."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_ROW_PAD", "1")).strip().lower() not in ("0", "false", "off", "no")


def guard_rows(t: int, cols: int) -> int:
    """Rows of zeros behind each slot of a field of ggml type ``t`` and K = ``cols`` (0 = none needed / switched off): the fewest whole
    rows covering :func:`gguf_llama_mmq.overread_bytes` (1 for every K >= 128 that is not a multiple of 256). Whole rows keep the slot a
    plain ``[rows + g, row_bytes]`` stack: the stride families walk ``W.stride(0)``, mmvq reads ``rows + g`` contiguous rows."""
    if not row_pad_on():
        return 0
    from flliper.jit_kernel import gguf_llama_mmq as gl

    need = gl.overread_bytes(int(t), int(cols))
    if need <= 0:
        return 0
    rb = _rb(int(t), int(cols))
    return -(-int(need) // int(rb))


_GUARD_SAID: set = set()


def note_guard(where: str, t: int, cols: int, g: int) -> None:
    """One FORMHP-GGUF-ROWPAD line per (where, type, K) and process: the layout decision a boot log can be read against."""
    key = (str(where), int(t), int(cols), int(g))
    if key in _GUARD_SAID:
        return
    _GUARD_SAID.add(key)
    import logging

    from flliper.jit_kernel import gguf_llama_mmq as gl

    rb = _rb(int(t), int(cols)) if int(cols) > 0 else 0
    logging.getLogger(__name__).info(
        "FORMHP-GGUF-ROWPAD %s ggml type %d K=%d: %d zeroed guard row(s) behind every slot (%d B per slot; the llama.cpp MMQ step of %d "
        "values reads %d B past a row) -> the prefill GEMM of this field may take llama.cpp's MoE MMQ (FLLIPER_FORMHP_GGUF_ROW_PAD=%s)",
        where, int(t), int(cols), int(g), int(g) * rb, gl.MMQ_ITER_K, max(0, gl.overread_bytes(int(t), int(cols))),
        "1" if row_pad_on() else "0")


def tag_slot_guard(buf: torch.Tensor, rows: int) -> torch.Tensor:
    """``buf`` = ``[n, rows + g, rb]`` with its guard rows ZEROED -> the ``[n, rows, rb]`` view of the slots, its storage tagged."""
    e = buf.element_size()
    stride = int(buf.stride(0)) * e
    g_bytes = (int(buf.shape[1]) - int(rows)) * int(buf.shape[2]) * e
    if g_bytes > 0:
        setattr(buf.untyped_storage(), _GUARD_ATTR, (stride, g_bytes, int(buf.storage_offset()) * e))
    return buf[:, : int(rows)]


def alloc_slots(n: int, rows: int, rb: int, g: int, device=None, dtype=torch.uint8) -> torch.Tensor:
    """``[n, rows, rb]`` slot stack; with ``g`` > 0 guard rows a view of ``[n, rows + g, rb]`` whose guard rows are zero (tagged)."""
    if int(g) <= 0:
        return torch.empty((int(n), int(rows), int(rb)), dtype=dtype, device=device)
    buf = torch.empty((int(n), int(rows) + int(g), int(rb)), dtype=dtype, device=device)
    buf[:, int(rows):].zero_()
    return tag_slot_guard(buf, int(rows))


def slot_guard_bytes(w: Optional[torch.Tensor]) -> int:
    """Zeroed bytes behind EVERY slot of the slot stack ``w`` ([S, rows, rb], rows contiguous) that its storage guarantees (0 = none)."""
    if w is None or not isinstance(w, torch.Tensor) or w.dim() != 3:
        return 0
    try:
        tag = getattr(w.untyped_storage(), _GUARD_ATTR, None)
    except Exception:  # noqa: BLE001 -- a tensor without a storage (meta / functional): no guarantee
        return 0
    if tag is None:
        return 0
    stride, g_bytes, off0 = (int(x) for x in tag)
    e = w.element_size()
    if int(w.stride(0)) * e != stride or int(w.stride(-1)) != 1 or int(w.stride(-2)) != int(w.shape[-1]):
        return 0
    if (int(w.storage_offset()) * e - off0) % stride:
        return 0  # not a view that starts at a slot boundary
    if int(w.shape[1]) * int(w.shape[2]) * e + g_bytes != stride:
        return 0  # a view of fewer rows than the slot's: the guard is not directly behind its last row
    return g_bytes


def guard_rows_of(w: Optional[torch.Tensor]) -> int:
    """Guard rows behind every slot of ``w`` (0 = none)."""
    g = slot_guard_bytes(w)
    return g // (int(w.shape[2]) * w.element_size()) if g else 0


def slot_rows_full(w: torch.Tensor) -> torch.Tensor:
    """The guarded stack ``w`` with its guard rows: ``[S, rows + g, rb]`` contiguous (the guard rows are zeros) -- for kernels that read
    contiguous experts of ``rows`` rows (mmvq); ``w`` itself when it has no guard."""
    g = guard_rows_of(w)
    if not g:
        return w
    return w.as_strided((int(w.shape[0]), int(w.shape[1]) + g, int(w.shape[2])), (int(w.stride(0)), int(w.stride(1)), 1))


def zero_slot_guards(w: Optional[torch.Tensor], lo: int = 0, hi: Optional[int] = None) -> int:
    """Zero the guard rows of slots ``[lo, hi)`` of the guarded stack ``w`` again (after a re-map that may have given those pages fresh,
    uninitialised memory); returns the slots zeroed (0 for a stack without a guard)."""
    g = guard_rows_of(w)
    if not g:
        return 0
    hi = int(w.shape[0]) if hi is None else min(int(hi), int(w.shape[0]))
    lo = max(0, int(lo))
    if hi <= lo:
        return 0
    slot_rows_full(w)[lo:hi, int(w.shape[1]):].zero_()
    return hi - lo


def check_block(block, hidden: int, strided: bool = False) -> Optional[str]:
    """None when ``block`` is a well-formed GGUF arena for ``hidden``, else the reason."""
    if not isinstance(block, GgufArenaBlock):
        return f"not a GGUF arena block: {type(block).__name__}"
    s, h = block.num_experts, int(hidden)
    if block.hidden != h:
        return f"arena hidden {block.hidden} != hidden_states {h}"
    i = block.inter
    try:
        want = {"w2": (s, h, _rb(block.t2, i))}
        if block.w13 is not None:
            if block.t1 != block.t3:
                return "w13 needs one ggml type for gate and up"
            want["w13"] = (s, 2 * i, _rb(block.t1, h))
        else:
            want["w1"] = (s, i, _rb(block.t1, h))
            want["w3"] = (s, i, _rb(block.t3, h))
    except Exception as exc:  # noqa: BLE001 -- an unknown type / ragged geometry is the reason
        return str(exc)
    if block.tt is None or tuple(block.tt.shape) != (s, 3) or block.tt.dtype != torch.int32:
        return f"arena.tt must be int32 [S, 3] (the slots' ggml types), got {None if block.tt is None else tuple(block.tt.shape)}"
    for name, shape in want.items():
        t = getattr(block, name)
        if t is None or tuple(t.shape) != shape:
            return f"arena.{name} shape {None if t is None else tuple(t.shape)} != {shape} (S={s} H={h} I={i})"
        if t.dtype != torch.uint8:
            return f"arena.{name} must be uint8 ggml blocks, got {t.dtype}"
        if t.stride(-1) != 1 or t.stride(-2) != t.shape[-1]:
            return f"arena.{name} rows are not contiguous (stride {t.stride()})"
        # the slot step every llama.cpp MoE kernel walks is rows x row_bytes of this field (registry.check_slot_stride, the
        # Strata PR #3788 rule: a stride that is not the kernel's step misaddresses every expert after the first)
        from flliper.srt.expfmt.descriptor import FormatStageRefused
        from flliper.srt.expfmt.registry import check_slot_stride

        if strided:
            # formhp-coldh2d-1031: the MMQ families walk experts by W.stride(0) bytes (moe.cuh / iq_mmq_kernels.cuh exp_stride): any
            # slot step (the zero-copy assist's mapped host rows) -- but never below one expert's bytes
            if int(t.stride(0)) < int(shape[1] * shape[2]) and int(shape[0]) > 1:
                return f"arena.{name} slot step {int(t.stride(0))} B is below one expert ({int(shape[1] * shape[2])} B)"
            continue
        # formhp-ggufpad-1031: a guarded stack's slot step is rows x row_bytes + its zeroed guard (every family takes it: the stride
        # families walk W.stride(0), mmvq reads the stack with its guard rows -- slot_rows_full)
        step = int(shape[1] * shape[2]) + slot_guard_bytes(t)
        try:
            check_slot_stride(-1, name, int(t.stride(0)), step)
        except FormatStageRefused as exc:
            return str(exc)
    return None


def block_from_projections(experts: Sequence, device=None, split: bool = False) -> GgufArenaBlock:
    """``[(gate, up, down), ...]`` canonical GGUF projections (codes uint8 [R, rb], extra = ggml type) -> an arena block: the
    same bytes stacked (no conversion). All experts of one block are of one layer (one type triple). ``split`` keeps w1 / w3
    apart even for one type (the boot-wide field set, formats/gguf.split_gate_up)."""
    if not experts:
        raise GgufArenaError("an arena block needs at least one expert")
    t1, t3, t2 = (int(p[5]) for p in experts[0])
    for g, u, d in experts:
        if (int(g[5]), int(u[5]), int(d[5])) != (t1, t3, t2):
            raise GgufArenaError("experts of one arena block must share the layer's ggml types")
    w2 = torch.stack([d[0] for _g, _u, d in experts])
    if t1 == t3 and not split:
        w13 = torch.stack([torch.cat([g[0], u[0]], 0) for g, u, _d in experts])
        blk = GgufArenaBlock(w2=w2, t1=t1, t3=t3, t2=t2, w13=w13)
    else:
        blk = GgufArenaBlock(w2=w2, t1=t1, t3=t3, t2=t2, w1=torch.stack([g[0] for g, _u, _d in experts]),
                             w3=torch.stack([u[0] for _g, u, _d in experts]))
    if device is not None:
        for f in blk.fields():
            if f == "tt":
                setattr(blk, f, getattr(blk, f).to(device).contiguous())
            else:
                setattr(blk, f, guarded_copy(getattr(blk, f), field_type(blk, f), field_cols(blk, f), device))
        if torch.device(device).type == "cuda":
            prepare_types(t1, t3, t2)
    return blk


def field_type(block: "GgufArenaBlock", f: str) -> int:
    """The ggml type of field ``f`` of ``block`` (w13 / w1 -> t1, w3 -> t3, w2 -> t2)."""
    return int({"w13": block.t1, "w1": block.t1, "w3": block.t3, "w2": block.t2}[f])


def field_cols(block: "GgufArenaBlock", f: str) -> int:
    """K of field ``f``: H for gate / up, I for down."""
    return int(block.inter) if f == "w2" else int(block.hidden)


def guarded_copy(src: torch.Tensor, t: int, cols: int, device=None, copy: bool = False) -> torch.Tensor:
    """formhp-ggufpad-1031: ``src`` [n, rows, rb] as a slot stack on ``device`` -- contiguous as before when the field needs no guard
    (:func:`guard_rows` 0: K a whole number of MMQ steps, the switch off), else a guarded stack (zeroed guard rows behind every slot,
    tagged). ``copy``: never hand back ``src``'s own storage (the callers that cloned before)."""
    g = guard_rows(int(t), int(cols))
    dev = src.device if device is None else device
    if g == 0:
        out = src.to(dev).contiguous()
        return out.clone() if copy and out.data_ptr() == src.data_ptr() else out
    n, rows, rb = (int(x) for x in src.shape)
    dst = alloc_slots(n, rows, rb, g, dev, src.dtype)
    dst.copy_(src)
    return dst


def slot_projections(block: GgufArenaBlock, slot: int):
    """Slot ``slot`` -> (gate, up, down) canonical projections (CPU copies of the slot's bytes; exact inverse of the packing)."""
    from flliper.srt.expfmt.record import Projection

    s, i = int(slot), block.inter

    def p(w, t):
        w = w.detach().to("cpu").contiguous()
        return Projection(w, torch.empty((int(w.shape[0]), 0), dtype=torch.uint8), 1.0, None, None, int(t))

    if block.w13 is not None:
        gate, up = block.w13[s, :i], block.w13[s, i:]
    else:
        gate, up = block.w1[s], block.w3[s]
    return p(gate, block.t1), p(up, block.t3), p(block.w2[s], block.t2)


def write_slot(block: GgufArenaBlock, slot: int, gate, up, down) -> None:
    """Copy one expert's canonical projections into ``slot`` (the swap's / loader's write; types must match the block)."""
    if (int(gate[5]), int(up[5]), int(down[5])) != (block.t1, block.t3, block.t2):
        raise GgufArenaError(f"slot write with types {(gate[5], up[5], down[5])} into a {(block.t1, block.t3, block.t2)} arena")
    s, i = int(slot), block.inter
    if block.w13 is not None:
        block.w13[s, :i].copy_(gate[0], non_blocking=True)
        block.w13[s, i:].copy_(up[0], non_blocking=True)
    else:
        block.w1[s].copy_(gate[0], non_blocking=True)
        block.w3[s].copy_(up[0], non_blocking=True)
    block.w2[s].copy_(down[0], non_blocking=True)
    block.tt[s].copy_(types_tensor(block.t1, block.t3, block.t2, 1)[0], non_blocking=True)


_PREPARED: set = set()


def _arm_types(*types) -> None:
    """Load-time hook (never from a forward / capture): arm the llama.cpp kernels of these ggml types on this process's card --
    the IQ-MMQ JIT of PR #36122 (build or named refusal) and the G12 IQ3_S rule (the image's sgl-kernel wheel without the
    ``ggml_iq3s_grid_ggml`` marker decodes IQ3_S grid value 15 as 15.5: then every IQ3_S MoE call must run the JIT kernel, and a
    rank without it refuses the load by name -- layers/quantization/gguf.iq_mmq_prepare / _iq3s_load_guard, Form A's G6/G12)."""
    want = tuple(sorted({int(t) for t in types} - _PREPARED))
    if torch.cuda.is_available():
        # formhp-ggufops-1031: compile + self-test the fused small-op chain on this process's card (verdict kept per card; a load-time, eager call)
        from flliper.srt.expfmt.kernel_impl import gguf_fuse

        gguf_fuse.prepare(torch.device("cuda", torch.cuda.current_device()))
        if len(types) > 1 and len({int(t) for t in types[:-1]}) == 1:
            # the five launches of a decode round (gguf_routed): the library, and this card's answer to made-up experts of the layer's two types
            from flliper.srt.expfmt.kernel_impl import gguf_routed

            from flliper.srt.expfmt.kernel_impl import gguf_tiles

            for kernels in (gguf_routed, gguf_tiles):            # (gguf_tiles: a prompt's calls)
                kernels.prepare(torch.device("cuda", torch.cuda.current_device()), int(types[0]), int(types[-1]), activation_limit())
    if not want or not torch.cuda.is_available():
        return
    from flliper.srt.layers.quantization.gguf import iq_mmq_prepare

    iq_mmq_prepare(*want)
    if llama_mmq_on():
        # formhp-ggufpf-1031: llama.cpp's MoE MMQ for the prefill-size tier calls of these types (build or named refusal; load time)
        from flliper.jit_kernel import gguf_llama_mmq as gl

        for t in want:
            if t in gl.TYPES:
                gl.prepare(t)
    from flliper.jit_kernel import gguf_llama_mmq as _gl

    if _gl.mv_env_on():
        # formhp-ggufpeer-1031: the live-lane MMVQ of the decode-size tier calls -- build, self-test against the old kernel on this card, speed gate
        for t in want:
            if t in _gl.TYPES:
                mv_selftest(t)
    _PREPARED.update(want)


def prepare_types(*types) -> None:
    """:func:`_arm_types`, then a prompt's whole call for the pair (gate / up, down) on this card against the exact result of made-up experts: a start whose experts would be wrong ends here."""
    _arm_types(*types)
    if len(types) > 1 and len({int(t) for t in types[:-1]}) == 1 and torch.cuda.is_available():
        from flliper.srt.expfmt.kernel_impl import gguf_routed

        t1, t2 = int(types[0]), int(types[-1])
        gguf_routed.check_prompt(lambda x, gu, down, ids, w: masked_moe(x, GgufArenaBlock(w2=down, t1=t1, t3=t1, t2=t2, w13=gu), ids, w, out_fp32=True), torch.device("cuda", torch.cuda.current_device()),
                                 t1, t2, activation_limit())


def _dequant_f32(q: torch.Tensor, t: int, rows: int, cols: int) -> torch.Tensor:
    """llama.cpp's dequantiser into fp32 (a16 switch); IQ3_S through the torch decode while the wheel grid is the old one (G12)."""
    from flliper.srt.layers.quantization import gguf as fa

    if int(t) == 21 and not fa.IQ3S_WHEEL_GRID_FIXED:
        return fa._iq3s_dequant_rows(q.contiguous(), torch.float32)
    return fa.ggml_dequantize(q.contiguous(), int(t), rows, cols, torch.float32)


def payload_to_projections(fields):
    """A swap payload of ONE slot (``{field: [1, ...]}``, the block's fields incl. ``tt``) -> (gate, up, down) canonical projections
    on the CPU -- the same bytes; the types come from the payload's own ``tt``."""
    from flliper.srt.expfmt.record import Projection

    t1, t3, t2 = (int(x) for x in fields["tt"].reshape(-1, 3)[0].tolist())

    def p(w, t):
        w = w.detach().to("cpu").contiguous()
        return Projection(w, torch.empty((int(w.shape[0]), 0), dtype=torch.uint8), 1.0, None, None, int(t))

    w2 = fields["w2"].reshape(fields["w2"].shape[-2:])
    if "w13" in fields:
        w13 = fields["w13"].reshape(fields["w13"].shape[-2:])
        i = int(w13.shape[0]) // 2
        return p(w13[:i], t1), p(w13[i:], t3), p(w2, t2)
    return p(fields["w1"].reshape(fields["w1"].shape[-2:]), t1), p(fields["w3"].reshape(fields["w3"].shape[-2:]), t3), p(w2, t2)


def lane_skip_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_LANE_SKIP`` (default on, formhp-coldh2d-1031): the MMQ families skip dead lanes (ids -1) instead of
    computing them on slot 0. 0 = the old lanes (A/B only)."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_LANE_SKIP", "1")).strip().lower() not in ("0", "false", "off", "no")


def decode_mmq_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_DECODE_MMQ`` (default on, formhp-ggufdec-1031): a tier call WITH dead lanes (the Form B tiers: a
    lane whose expert lives on another tier is -1) takes the lane-skipping IQ-MMQ JIT for an I-quant projection at every m, not
    the wheel mmvq ``ggml_moe_a8_vec``. Why: mmvq has no lane skip -- it computes EVERY lane (dead ones on slot 0) with one
    single-warp CTA per output row and lane (``GGML_CUDA_MMV_Y`` 1): the NF ffn_down (IQ4_NL, 2560 rows) at bs1 verify (T 8 x
    K 10 = 80 lanes) is a grid of 204 800 one-warp CTAs per layer on EACH tier, although a tier owns ~1/3 of the lanes
    (formb225: 3080 peer ``compute_layer_us`` 443 vs NVFP4 Marlin 60, 5090 ``host_marlin_ms`` 14.5 vs 4.0 per round). The
    IQ-MMQ MoE kernel (4-assignment blocks, ``exp_idx < 0`` blocks zero-filled) is the one the IQ3_S gate/up already take at
    decode on this image (G12), and the one every I-quant takes in prefill. 0 = the old rule (mmvq for m <= the MMQ gates;
    A/B only)."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_DECODE_MMQ", "1")).strip().lower() not in ("0", "false", "off", "no")


def arith() -> str:
    """``FLLIPER_FORMHP_GGUF_ARITH``: ``llama`` (default) | ``a16`` (measurement switch)."""
    v = str(os.environ.get("FLLIPER_FORMHP_GGUF_ARITH", "llama") or "llama").strip().lower()
    if v not in ("llama", "a16"):
        raise GgufArenaError(f"FLLIPER_FORMHP_GGUF_ARITH={v!r} (llama|a16)")
    return v


class _Routing:
    """One call's routing: ``ids`` [T, K] (dead lanes on slot 0: the mmvq vector kernel reads every lane's id), ``ids_live`` [T, K]
    (dead lanes -1, formhp-coldh2d-1031: the MMQ families align on these -- the align kernel shifts ids by +1, so -1 lands in
    bucket 0 whose blocks get expert id -1, which ``moe_q`` / the IQ-MMQ JIT skip (``exp_idx < 0``): a dead lane costs nothing
    instead of a full product on slot 0), the alignments per MMQ block size (built lazily, reused by the down projection exactly as
    llama.cpp's mul_mat_id reuses its row mapping)."""

    def __init__(self, ids: torch.Tensor, num_slots: int, ids_live: Optional[torch.Tensor] = None, fused: bool = False):
        self.fused = bool(fused)  # formhp-ggufops-1031: the alignment sanitiser as one Triton launch (gguf_fuse.sanitize)
        self.ids = ids
        self.ids_live = ids if ids_live is None else ids_live
        self.E = int(num_slots)
        self._al = {}
        self.skipped = ids_live is not None  # an MMQ family ran on ids_live: its dead lanes' output rows are unwritten

    def llama_route(self, t: int):
        """formhp-ggufpf-1031: the routing llama.cpp's MoE MMQ reads (expert-sorted compact lane lists + bounds; dead lanes skipped),
        built once per tier call and shared by its gate/up and down GEMMs (as ``aligned`` for the old families)."""
        r = self._al.get("llama")
        if r is None:
            from flliper.jit_kernel import gguf_llama_mmq as gl

            r = gl.route(self.ids_live, self.E, int(t))
            self._al["llama"] = r
        return r

    def live_lanes(self, t: int):
        """formhp-ggufpeer-1031: the live-lane list of the decode-size MMVQ ([n_live | lanes]), built once per tier call (one launch) and
        shared by its gate/up and down GEMMs."""
        r = self._al.get("lanes")
        if r is None:
            from flliper.jit_kernel import gguf_llama_mmq as gl

            r = gl.live_lanes(self.ids_live, self.E, int(t))
            self._al["lanes"] = r
        return r

    def aligned(self, block: int):
        a = self._al.get(block)
        if a is None:
            from flliper.srt.layers.quantization.gguf import _gguf_align as moe_align_block_size, sanitize_moe_expert_ids   # formhp-detalign-1031

            st, ex, n = moe_align_block_size(self.ids_live, block, self.E)
            # trailing (stale, possibly in-range) and out-of-range blocks -> -1: formhp-ggufhang-1031 -- the first trailing block
            # passes the wheel kernel's `>` guard and read an UNMAPPED host-arena row after a KV-elastic shrink (formb225)
            if self.fused:
                from flliper.srt.expfmt.kernel_impl import gguf_fuse

                a = (st, gguf_fuse.sanitize(ex, n, block, self.E), n)
            else:
                a = (st, sanitize_moe_expert_ids(ex, n, block, self.E), n)
            self._al[block] = a
        return a


def kernel_for(t: int, m: int, num_slots: int, top_k: int, strided: bool = False, *, masked: bool = False,
               cols: Optional[int] = None) -> str:
    """The llama.cpp kernel family one mul_mat_id of ggml type ``t`` over ``m`` tokens takes (Form A's tuned thresholds):
    ``iq_mmq`` (PR #36122 JIT; for IQ3_S at every M while the wheel grid is the old one, G12), ``mmq`` (wheel ggml_moe_a8, legacy
    / K types, M > 64), ``mmvq`` (wheel ggml_moe_a8_vec). Raises for a type none of them computes on this card.

    ``masked`` (formhp-ggufdec-1031): the call's dead lanes are -1 in the routing the MMQ families align on (a Form B tier);
    then an I-quant takes ``iq_mmq`` at every m (``decode_mmq_on``), ``cols`` = the projection's K (the JIT's K alignment;
    None = not checked, the caller vouches)."""
    from flliper.jit_kernel import gguf_iq_mmq_policy as pol
    from flliper.srt.layers.quantization import gguf as fa

    t = int(t)
    iq_ready = t in pol.IQ_MMQ_TYPES and fa._iq_mmq_ready(t)
    if strided:
        # formhp-coldh2d-1031: a strided slot stack (mapped host rows) -- only the families that take W.stride(0); the m thresholds are
        # speed choices, every family computes every m
        if t in fa.MMQ_QUANT_TYPES:
            return "mmq"
        if iq_ready:
            return "iq_mmq"
        raise GgufArenaError(f"ggml type {t}: no MoE kernel with an expert stride on this card (mmvq reads contiguous experts only)")
    if t == 21 and not fa.IQ3S_WHEEL_GRID_FIXED:
        if iq_ready and pol.moe_mmq_decode_shape_ok(m, num_slots, top_k):
            return "iq_mmq"
        raise GgufArenaError("IQ3_S experts: the image's sgl-kernel wheel decodes IQ3_S with the old grid (no ggml_iq3s_grid_ggml) "
                             "and the IQ-MMQ JIT is not ready on this card -- refused (prepare_types at load arms it)")
    if iq_ready and pol.moe_mmq_shape_ok(m, num_slots, top_k):
        return "iq_mmq"
    if (masked and iq_ready and decode_mmq_on() and pol.moe_mmq_decode_shape_ok(m, num_slots, top_k)
            and (cols is None or pol.k_aligned(t, int(cols)))):
        return "iq_mmq"  # formhp-ggufdec-1031: dead lanes skipped instead of an mmvq CTA per row and lane
    if t in fa.MMQ_QUANT_TYPES and m > 64:
        return "mmq"
    if t in fa.MMVQ_QUANT_TYPES:
        return "mmvq"
    if iq_ready:
        return "iq_mmq"
    raise GgufArenaError(f"ggml type {t}: no llama.cpp MoE kernel on this card (mmvq / mmq / IQ-MMQ)")


def llama_mmq_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_LLAMA_MMQ`` (default on, formhp-ggufpf-1031): prefill-size tier calls take llama.cpp's MoE MMQ
    (jit_kernel/gguf_llama_mmq.py) instead of the dp4a 4-assignment kernels. 0 = the old kernels at every size."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", "1")).strip().lower() not in ("0", "false", "off", "no")


def _llama_mmq_take(x, w, t: int, rt: _Routing) -> bool:
    """formhp-ggufpf-1031: does this mul_mat_id take llama.cpp's MoE MMQ? A prefill size (gguf_llama_mmq.MIN_TOKENS..MAX_TOKENS
    tokens), eager (never inside a capture: decode / graph windows keep the kernels they captured), the module built for this card
    and not failed its real-data check, K and the expert stride whole blocks of the type."""
    if not llama_mmq_on() or w.dim() != 3:
        return False
    from flliper.jit_kernel import gguf_llama_mmq as gl

    if not gl.ready(int(t)):
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    # formhp-ggufpad-1031: a K the MMQ step reads past (the down projection, K = I = 640) takes it only over a guarded stack -- zeroed
    # rows behind every slot, read off the stack's storage (slot_guard_bytes); a stack without them keeps the old kernel
    return gl.shape_ok(int(t), int(rt.ids.shape[0]), int(x.shape[-1]), int(w.stride(0)) * int(w.element_size()),
                       tail_bytes=slot_guard_bytes(w))


# ---------------------------------------------------------------------------------------------------------------------
# formhp-ggufpeer-1031: the live-lane MMVQ of the decode-size tier calls (jit_kernel/gguf_llama_mmq.py, section "live-lane MMVQ")
# ---------------------------------------------------------------------------------------------------------------------
def mv_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_LIVE_MMVQ`` (default on, formhp-ggufpeer-1031): decode-size tier calls take llama.cpp's mmvq loop with a
    live-lane list (the card's self-test and speed gate decide per type / form / size). 0 = the old kernels."""
    from flliper.jit_kernel import gguf_llama_mmq as gl

    return gl.mv_env_on()


def mv_form(x, rt: "_Routing") -> str:
    T, K = int(rt.ids.shape[0]), int(rt.ids.shape[1])
    return "lane" if int(x.shape[0]) == T * K and K > 1 else "token"


def mv_take_any(block: "GgufArenaBlock", T: int, K: int) -> bool:
    """Does any projection of a call of ``T`` x ``K`` lanes take the live-lane MMVQ (the planner of ``_any_mmq``)?"""
    from flliper.jit_kernel import gguf_llama_mmq as gl

    if not gl.mv_serving():
        return False
    H, i = block.hidden, block.inter
    projs = (((block.t1, H, "token"), (block.t2, i, "lane")) if block.w13 is not None
             else ((block.t1, H, "token"), (block.t3, H, "token"), (block.t2, i, "lane")))
    return any(gl.mv_ok(int(t), f, int(T), int(K)) and gl.mv_shape_ok(int(t), int(c), gl.TYPES[int(t)][1]) for t, c, f in projs)


def _mv_run(x, w, t: int, rows: int, top_k: int, tokens: int, rt: "_Routing", strided: bool) -> Optional[torch.Tensor]:
    """The decode-size kernel's result of this mul_mat_id, or None (the call keeps the other kernels). The kernel is the one the card's
    load-time race picked for (type, form, size): the live-lane MMVQ or llama.cpp's MoE MMQ at its smallest tile (J = 8). Capture-safe:
    launches only, static shapes; the verdict (value check + speed gate) was taken at load time on this card."""
    if w.dim() != 3 or int(w.stride(-1)) != 1 or int(w.stride(-2)) != int(w.shape[-1]):
        return None
    from flliper.jit_kernel import gguf_llama_mmq as gl

    if not gl.mv_serving():
        return None
    T, K = int(rt.ids.shape[0]), int(rt.ids.shape[1])
    form = mv_form(x, rt)
    kind = gl.mv_kind(int(t), form, T, K)
    if kind is None or not gl.mv_shape_ok(int(t), int(x.shape[-1]), int(w.stride(0)) * int(w.element_size())):
        return None
    try:
        if kind == "mmq":
            # the MMQ K step reads past a row of K % 256 != 0: only over a guarded stack (formhp-ggufpad-1031)
            need = gl.overread_bytes(int(t), int(x.shape[-1]))
            if need < 0 or (need > 0 and slot_guard_bytes(w) < need):
                return None
            return gl.gemm(x, w, rt.llama_route(int(t)), int(t), T, K, form == "lane")
        return gl.gemv(x, w, rt.ids_live, rt.live_lanes(int(t)), int(t), form == "lane")
    except Exception as exc:  # noqa: BLE001 -- a refusal before / at the launch: the old kernels serve, the decode kernel is off here
        gl.mv_fail(int(t), form, f"{kind} call raised {type(exc).__name__}: {str(exc)[:300]}")
        return None


def _mv_time_us(fn, dev: torch.device, flush, reps: int = 7, warm: int = 2) -> float:
    """Median wall time of ``fn()`` in microseconds, the L2 flushed before each timed run (cold weights, as in a decode round)."""
    import statistics
    import time

    for _ in range(warm):
        fn()
    out = []
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        for _ in range(reps):
            flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize(dev)
            out.append(a.elapsed_time(b) * 1e3)
    else:
        for _ in range(reps):
            flush()
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e6)
    return float(statistics.median(out))


def _mv_l2_flush(dev: torch.device):
    if dev.type != "cuda":
        return lambda: None
    try:
        l2 = int(getattr(torch.cuda.get_device_properties(dev), "L2_cache_size", 0)) or (96 << 20)
    except Exception:  # noqa: BLE001
        l2 = 96 << 20
    buf = torch.empty(min(max(2 * l2, 8 << 20), 256 << 20), dtype=torch.uint8, device=dev)
    return lambda: buf.zero_()


#: self-test geometry (the Form B NF tier call: H 2560, I 640, top-k 10; 48 experts of which each size's live lanes touch ~a third)
_MV_TOP_K = 10
_MV_E = 48


def _mv_geometry(t: int, form: str) -> Tuple[int, int]:
    """(rows, K) of the self-test projection: gate/up K = H 2560 (rows of the fused w13); down K = I 640 where the type's block divides it."""
    from flliper.jit_kernel import gguf_llama_mmq as gl

    qk = gl.TYPES[int(t)][0]
    if form == "token":
        return 1280, 2560
    return (2560, 640) if 640 % qk == 0 else (1280, 2560)


def mv_race(t: int, form: str, dev: torch.device, *, old_fn=None, cands=None, ts=None, gate: Optional[float] = None) -> dict:
    """The load-time check of the decode-size kernels for ggml type ``t`` / ``form`` on this card: real-format random blocks (finite
    scales), a tier-like routing (~35 % live lanes), each candidate (the live-lane MMVQ, llama.cpp's MoE MMQ at tile width 8) against the
    old kernel -- value (``gguf_llama_mmq.compare``) and time (cold weights). Per size the fastest candidate that is equal and at most
    ``gate`` x the old kernel's time wins; the walk stops at the first size without a winner, so a winner serves its size and every
    smaller one. ``old_fn`` / ``cands`` (tests) replace the kernels: ``fn(x, w, ids, ids_live, rows, form) -> y``."""
    from flliper.jit_kernel import gguf_llama_mmq as gl

    ts = tuple(ts if ts is not None else gl.MV_TS)
    gate = float(gl.MV_GATE_RATIO if gate is None else gate)
    rows, cols = _mv_geometry(t, form)
    rb = _rb(int(t), cols)
    g = guard_rows(int(t), cols)
    w = alloc_slots(_MV_E, rows, rb, g, dev)
    w.copy_(gl.synth_weights(int(t), _MV_E, rows, cols, dev))
    K = _MV_TOP_K

    def old_default(x, w_, ids, ids_live, rows_, form_):
        rt = _Routing(ids, _MV_E, ids_live)
        return _mul_mat_id_old(x, w_, int(t), rows_, 1 if form_ == "lane" else K, int(ids.shape[0]) * (K if form_ == "lane" else 1), rt)

    def mmvq_default(x, w_, ids, ids_live, rows_, form_):
        return gl.gemv(x, w_, ids_live, gl.live_lanes(ids_live, _MV_E, int(t)), int(t), form_ == "lane")

    def mmq_default(x, w_, ids, ids_live, rows_, form_):
        return gl.gemm(x, w_, gl.route(ids_live, _MV_E, int(t)), int(t), int(ids.shape[0]), K, form_ == "lane")

    old_fn = old_fn or old_default
    if cands is None:
        cands = {"mmvq": mmvq_default}
        need = gl.overread_bytes(int(t), cols)
        if gl.ready(int(t)) and need >= 0 and (need == 0 or slot_guard_bytes(w) >= need):
            cands["mmq"] = mmq_default
    flush = _mv_l2_flush(dev)
    rec = {"verdict": "ok", "tmax": 0, "us": {}, "win": {}, "geometry": (rows, cols)}
    dead_cands: Dict[str, str] = {}
    gen = torch.Generator(device="cpu")
    gen.manual_seed(77 + int(t))
    try:
        for T in ts:
            ids_raw = torch.randint(0, _MV_E, (T, K), generator=gen, dtype=torch.int32)
            dead = torch.rand((T, K), generator=gen) < 0.65
            dead[0, 0] = False
            ids_live = torch.where(dead, torch.full_like(ids_raw, -1), ids_raw).to(dev).contiguous()
            ids = torch.where(dead, torch.zeros_like(ids_raw), ids_raw).to(dev).contiguous()
            xr = T * K if form == "lane" else T
            x = torch.randn((xr, cols), generator=gen, dtype=torch.float32).to(dev)
            ref = old_fn(x, w, ids, ids_live, rows, form)
            old_us = _mv_time_us(lambda: old_fn(x, w, ids, ids_live, rows, form), dev, flush)
            n_exp = int(torch.unique(ids_live[ids_live >= 0]).numel())
            row = {"old": old_us, "n_exp": n_exp}
            best, best_us = None, None
            for name, fn in cands.items():
                if name in dead_cands:
                    continue
                try:
                    got = fn(x, w, ids, ids_live, rows, form)
                    state, why = gl.compare(int(t), got, ref, ids_live >= 0, form)
                    if state != "ok":
                        dead_cands[name] = f"value check {state} at T={T}: {why}"
                        continue
                    us = _mv_time_us(lambda: fn(x, w, ids, ids_live, rows, form), dev, flush)
                except Exception as exc:  # noqa: BLE001 -- a candidate that cannot run must not serve
                    dead_cands[name] = f"raised {type(exc).__name__} at T={T}: {str(exc)[:200]}"
                    continue
                row[name] = us
                row[name + "_check"] = why
                if us <= gate * old_us and (best_us is None or us < best_us):
                    best, best_us = name, us
            rec["us"][int(T)] = row
            if best is None:
                break
            rec["win"][int(T)] = best
            rec["tmax"] = int(T)
        if rec["tmax"] == 0:
            rec["verdict"] = ("; ".join(f"{k}: {v}" for k, v in sorted(dead_cands.items())) or
                              "slower than the old kernel at the smallest size (gate " + f"{gate:.2f}x: " +
                              ", ".join(f"{k} {v:.1f} us" for k, v in rec["us"].get(int(ts[0]), {}).items() if k in cands) + " vs old " +
                              f"{rec['us'].get(int(ts[0]), {}).get('old', 0.0):.1f} us)")
        rec["dead"] = dict(dead_cands)
    except Exception as exc:  # noqa: BLE001 -- a self-test that cannot run must not let a kernel serve
        rec.update(verdict=f"self-test raised {type(exc).__name__}: {str(exc)[:300]}", tmax=0)
    finally:
        del w, flush
    return rec


def mv_selftest(t: int) -> None:
    """Load time (never from a forward / capture): build the module of ggml type ``t`` and run :func:`mv_race` for its forms on
    this process's card; the verdict (and the numbers) are kept per (card, type, form) and logged as FORMHP-GGUF-LIVE-MMVQ lines."""
    import logging

    from flliper.jit_kernel import gguf_llama_mmq as gl

    log = logging.getLogger(__name__)
    if not torch.cuda.is_available() or not gl.mv_prepare(int(t)):
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    for form in ("token", "lane"):
        if gl.mv_record_of(int(t), form) is not None:
            continue
        rec = mv_race(int(t), form, dev)
        gl.mv_record(int(t), form, rec)
        rows, cols = rec.get("geometry", (0, 0))
        rb = _rb(int(t), cols) if cols else 0
        for T, row in sorted(rec["us"].items()):
            by = row["n_exp"] * rows * rb
            gbs = lambda us: by / max(us, 1e-9) / 1e3  # noqa: E731
            log.info("%s selftest cuda:%d ggml type %d %s T=%d (%d live experts, %.1f MB of weights): old kernel %.1f us (%.0f GB/s)%s -> %s "
                     "(gate %.2fx)", gl.MV_MARK, dev.index, int(t), form, T, row["n_exp"], by / 1e6, row["old"], gbs(row["old"]),
                     "".join(f"; {k} {row[k]:.1f} us ({gbs(row[k]):.0f} GB/s)" for k in ("mmvq", "mmq") if k in row),
                     f"winner {rec['win'][T]}" if T in rec["win"] else "no winner", gl.MV_GATE_RATIO)
        ok = rec["verdict"] == "ok"
        (log.info if ok else log.warning)("%s %s (cuda:%d, ggml type %d, %s): %s", gl.MV_MARK, f"serves T <= {rec['tmax']} ({rec['win']})" if ok else "OFF", dev.index,
                                          int(t), form, "self-test passed, faster than the old kernel" if ok else rec["verdict"])


def _mul_mat_id(x, w, t: int, rows: int, top_k: int, tokens: int, rt: _Routing, strided: bool = False) -> torch.Tensor:
    """One llama.cpp mul_mat_id: Y[tokens * top_k, rows] = x[token(i)] . w[slot(i)] with q8_1 activations (fp32 in, fp32 out).

    formhp-ggufpf-1031: prefill sizes take llama.cpp's MoE MMQ (``_llama_mmq_take``); the first such call per card and type runs the
    old kernel beside it on the same data and keeps the module only if the live lanes agree (``gguf_llama_mmq.verify``).

    formhp-review5-1031: the check runs once per card, type AND form (gate/up reads its token's row, the down projection its lane's
    row: two quantiser index paths -- before, a type shared by gate/up and down had its down form never compared); the old kernel
    runs on a strided token subset (``gguf_llama_mmq.verify_tokens``, first and last token included) instead of the whole call, so
    the check's transient is bounded (<= VERIFY_TOKENS x K rows, ~26 MB at H 2560, k 10) instead of ~10x the call's fp32 output
    (2 GB at 2048 tokens on a 3080, unbooked); a host-side refusal of the module (RuntimeCheck / ggml abort -> exception) serves
    the old kernel and switches the module off for that card / type, named, instead of failing the tier call."""
    y = _mv_run(x, w, t, rows, top_k, tokens, rt, strided)
    if y is not None:
        return y
    if _llama_mmq_take(x, w, t, rt):
        from flliper.jit_kernel import gguf_llama_mmq as gl

        T, K = int(rt.ids.shape[0]), int(rt.ids.shape[1])
        lane_rows = int(x.shape[0]) == T * K and K > 1
        form = "lane" if lane_rows else "token"
        try:
            y = gl.gemm(x, w, rt.llama_route(int(t)), int(t), T, K, lane_rows)
        except Exception as exc:  # noqa: BLE001 -- a refusal before any launch: the old kernel serves, the module is off here
            gl.fail(int(t), f"{form} call raised {type(exc).__name__}: {str(exc)[:300]}")
            return _mul_mat_id_old(x, w, t, rows, top_k, tokens, rt, strided)
        if gl.needs_check(int(t), form):
            gl.note_first_use(int(t))
            idx = gl.verify_tokens(T, y.device)
            if idx is None:  # a small call: the whole call is the sample
                ref = _mul_mat_id_old(x, w, t, rows, top_k, tokens, rt, strided)
                got = y
                live = (rt.ids_live >= 0) if rt.skipped else None
            else:
                n = int(idx.numel())
                xs = x.index_select(0, idx) if not lane_rows else x.reshape(T, K, -1).index_select(0, idx).reshape(n * K, -1)
                rts = _Routing(rt.ids.index_select(0, idx).contiguous(), rt.E,
                               rt.ids_live.index_select(0, idx).contiguous() if rt.skipped else None, fused=rt.fused)
                ref = _mul_mat_id_old(xs, w, t, rows, top_k, n * (int(tokens) // T), rts, strided)
                got = y.view(T, K, -1).index_select(0, idx).reshape(n * K, -1)
                live = (rts.ids_live >= 0) if rts.skipped else None
            ok = gl.verify(int(t), got, ref, live, form=form)
            if not ok:
                if idx is None:
                    return ref  # the old kernel's result on the whole call
                del y, got, ref  # the module's rows are not served: the old kernel's whole call instead
                return _mul_mat_id_old(x, w, t, rows, top_k, tokens, rt, strided)
        return y
    return _mul_mat_id_old(x, w, t, rows, top_k, tokens, rt, strided)


def _mul_mat_id_old(x, w, t: int, rows: int, top_k: int, tokens: int, rt: _Routing, strided: bool = False) -> torch.Tensor:
    """The dp4a / mmvq families (PR #36122 IQ-MMQ JIT, sgl-kernel ggml_moe_a8 / ggml_moe_a8_vec)."""
    from flliper.jit_kernel import gguf_iq_mmq_policy as pol
    from flliper.srt.layers.quantization import gguf as fa

    k = kernel_for(t, int(rt.ids.shape[0]), rt.E, int(rt.ids.shape[1]), strided, masked=rt.skipped, cols=int(x.shape[-1]))
    if k == "mmvq":
        ids = rt.ids if top_k == int(rt.ids.shape[1]) else rt.ids.reshape(-1, 1)
        g = guard_rows_of(w)
        if g:
            # formhp-ggufpad-1031: mmvq walks contiguous experts of ``row`` rows -- a guarded stack IS that with rows + g rows (the guard
            # rows are zeros -> zero output rows, dropped); the kernel choice stays the one of before
            return fa.ggml_moe_a8_vec(x, slot_rows_full(w), ids, top_k, int(t), rows + g, tokens)[:, :rows].contiguous()
        return fa.ggml_moe_a8_vec(x, w, ids, top_k, int(t), rows, tokens)
    if k == "mmq":
        st, ex, n = rt.aligned(fa._ggml_moe_get_block_size(int(t)))
        return fa.ggml_moe_a8(x, w, st, ex, n, int(t), rows, top_k, tokens)
    st, ex, n = rt.aligned(pol.IQ_MOE_MMQ_BLOCK_SIZE)
    return fa._iq_mmq_mod.moe_a8(x, w, st, ex, n, int(t), rows, top_k, tokens)


def _any_mmq(block: GgufArenaBlock, T: int, K: int, strided: bool = False, masked: bool = False) -> bool:
    """Does any projection of this call take an MMQ family (the only kernels that align on ids and can skip a lane)? mmvq-only
    calls (decode, m <= 64) keep the old lanes exactly -- no extra op in a captured window. ``masked``: the call has dead lanes
    (formhp-ggufdec-1031, ``kernel_for``)."""
    H, i = block.hidden, block.inter
    projs = ((block.t1, H), (block.t2, i)) if block.w13 is not None else ((block.t1, H), (block.t3, H), (block.t2, i))
    if not strided and masked and mv_take_any(block, T, K):
        return True  # formhp-ggufpeer-1031: the live-lane MMVQ skips dead lanes too (it reads ids_live)
    return strided or any(
        kernel_for(int(t), int(T), int(block.num_experts), int(K), masked=masked, cols=int(c)) != "mmvq" for t, c in projs
    )


def activation_limit() -> float:
    """The boot's expert kind's limit c of ``down(silu(min(gate x, c)) * clip(up x, -c, c))``; 0 = none (every model but DeepSeek-V4 / V4.1)."""
    from flliper.srt.expfmt.entry import current_kind

    return float(current_kind().clamp)


def _llama(x, block: GgufArenaBlock, safe_ids, weights, live: Optional[torch.Tensor] = None, strided: bool = False) -> torch.Tensor:
    """sum_k w_k * down(swiglu(gate x, up x)) with llama.cpp's number handling: f32 activations quantised to q8_1 per 32 values
    inside each kernel, f32 kernel outputs, ggml's CUDA swiglu ``x / (1 + expf(-x)) * g`` in f32, the expert outputs weighted
    and added in f32 in slot order k = 0..K-1 (build_moe_ffn's ggml_add chain). Returns fp32 [T, H].

    ``live`` [T, K] bool (formhp-coldh2d-1031, None = every lane live): dead lanes are skipped by the MMQ families and their rows
    zeroed (device-only ``where``: graph-capture safe, no host read); a live lane's value is unchanged (each output row is its own
    q8_1 dot products, whatever else shares its block), a dead lane adds an exact 0 instead of ``product(slot 0) x 0``."""
    T, K = int(safe_ids.shape[0]), int(safe_ids.shape[1])
    i, H = block.inter, block.hidden
    xf = x.float().contiguous()
    ids_live = None
    if live is not None and (lane_skip_on() or strided):         # (also where no kernel of this call can skip a lane: mmvq computes a dead one on place 0, whose bytes may be no numbers)
        ids_live = torch.where(live, safe_ids, torch.full_like(safe_ids, -1)).contiguous()
    rt = _Routing(safe_ids, block.num_experts, ids_live)
    if block.w13 is not None:
        gu = _mul_mat_id(xf, block.w13, block.t1, 2 * i, K, T, rt, strided)
        g, u = gu[:, :i], gu[:, i:]
    else:
        g = _mul_mat_id(xf, block.w1, block.t1, i, K, T, rt, strided)
        u = _mul_mat_id(xf, block.w3, block.t3, i, K, T, rt, strided)
    lm = None
    if ids_live is not None:
        lm = live.reshape(T * K, 1)
        zero = torch.zeros((), dtype=g.dtype, device=g.device)
        g, u = torch.where(lm, g, zero), torch.where(lm, u, zero)  # unwritten rows of skipped lanes -> exact 0
    limit = activation_limit()
    if limit > 0.0:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    h = (g / (1.0 + torch.exp(-g)) * u).contiguous()
    y = _mul_mat_id(h, block.w2, block.t2, H, 1, T * K, rt, strided).view(T, K, H)
    if lm is not None:
        y = torch.where(live.view(T, K, 1), y, torch.zeros((), dtype=y.dtype, device=y.device))
    out = y[:, 0] * weights[:, 0:1]
    for k in range(1, K):
        out = out + y[:, k] * weights[:, k:k + 1]
    return out


def _llama_fused(x, block: GgufArenaBlock, ids_local, topk_weights, strided: bool, rsf: Optional[float], out_fp32: bool, add) -> torch.Tensor:
    """formhp-ggufops-1031: :func:`_llama` + the tail of :func:`masked_moe` with the small-op chain fused (kernel_impl/gguf_fuse.py): the same
    llama.cpp GEMMs on the same routing, between them four Triton launches (prep, sanitiser, SwiGLU, weighted sum + scale + add + cast) instead of
    ~50 torch kernels; bit-identical (the card's self-test pins it). ``add`` is evaluated after the down GEMM, before the sum -- where the
    Marlin lean chain evaluates it (the host window stamps ``host_marlin`` there and joins the shared expert's stream). Returns the tier's
    output: fp32 [T, H] when ``out_fp32``, else in the activations' dtype."""
    from flliper.srt.expfmt.kernel_impl import gguf_fuse as F

    T, K = int(ids_local.shape[0]), int(ids_local.shape[1])
    i, H = block.inter, block.hidden
    skip = lane_skip_on() or strided                             # _llama's rule: every kernel's dead lanes are set to 0, whatever place 0 holds
    safe, ids_live, weights = F.prep(ids_local, topk_weights, skip)
    xf = x.float().contiguous()
    rt = _Routing(safe, block.num_experts, ids_live, fused=True)
    if block.w13 is not None:
        gu = _mul_mat_id(xf, block.w13, block.t1, 2 * i, K, T, rt, strided)
    else:
        g = _mul_mat_id(xf, block.w1, block.t1, i, K, T, rt, strided)
        u = _mul_mat_id(xf, block.w3, block.t3, i, K, T, rt, strided)
        gu = torch.cat([g, u], dim=1)
        del g, u  # formhp-ggufpf-1031: the halves die with the cat -- the fused chain's priced peak holds gu only (gguf.prefill_tier_transient_bytes)
    h = F.swiglu(gu, i, ids_live, activation_limit())
    y = _mul_mat_id(h, block.w2, block.t2, H, 1, T * K, rt, strided)
    a = add() if callable(add) else add
    return F.ksum(y, weights, ids_live, T, K, rsf, a, torch.float32 if out_fp32 else x.dtype)


def add_into(arena: GgufArenaBlock, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, anew: bool = False) -> bool:
    """``out`` (fp32 [T, H]) += the tier call (``anew``: = the tier call), for a kernel that adds where the sums stand (``gguf_tiles``); False = it does not serve here, nothing was done."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles

    ids = ids.to(torch.int32)
    if arith() != "llama" or out.dtype != torch.float32 or not out.is_contiguous() or not gguf_tiles.takes(x, arena.w13, arena.w2, arena.t1, arena.t3, arena.t2, ids):
        return False
    if not anew and not gguf_tiles.adds(x, arena.t1, arena.t2):  # (this card adds wrongly: the start has said so)
        return False
    why = check_block(arena, int(x.shape[-1]), False)
    if why is not None:
        raise GgufArenaError(why)
    gguf_tiles.run(x, arena.w13, arena.w2, arena.t1, arena.t2, ids, weights, activation_limit(), add=None if anew else out, out=out)
    return True


def _a16(x, block: GgufArenaBlock, ids, weights) -> torch.Tensor:
    """Measurement switch: exact fp32 weights (llama.cpp CUDA dequantisers) x fp32 activations, per routed slot."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise GgufArenaError("FLLIPER_FORMHP_GGUF_ARITH=a16 is eager only (it reads the slot set on the host); "
                             "captured windows run the llama arithmetic")
    T, K = int(ids.shape[0]), int(ids.shape[1])
    h_, i = block.hidden, block.inter
    xf, limit = x.float(), activation_limit()
    out = torch.zeros((T, h_), dtype=torch.float32, device=x.device)
    for s in torch.unique(ids[ids >= 0]).tolist():
        tok, kk = torch.nonzero(ids == s, as_tuple=True)
        g, u, d = slot_projections_device(block, int(s))
        wg = _dequant_f32(g, block.t1, i, h_)
        wu = _dequant_f32(u, block.t3, i, h_)
        wd = _dequant_f32(d, block.t2, h_, i)
        xs = xf[tok]
        a, b = xs @ wg.T, xs @ wu.T
        if limit > 0.0:
            a, b = a.clamp(max=limit), b.clamp(-limit, limit)
        hh = a * torch.sigmoid(a) * b
        out.index_add_(0, tok, (hh @ wd.T) * weights[tok, kk].float().unsqueeze(1))
    return out


def slot_projections_device(block: GgufArenaBlock, s: int):
    i = block.inter
    if block.w13 is not None:
        return block.w13[s, :i].contiguous(), block.w13[s, i:].contiguous(), block.w2[s]
    return block.w1[s], block.w3[s], block.w2[s]


#: these kernels compute ``ExpertKind.clamp`` (:func:`activation_limit`: the fused launch, the torch chain and the a16 reference); the entries' ``register_kernel`` say the same
LIMIT = True


def masked_moe(hidden_states, arena: GgufArenaBlock, ids_local, topk_weights, mode=None, workspace=None, inplace=False,
               routed_scaling_factor=None, *, masked_weights=False, out_fp32=False, add=None, strided=False):
    """The GGUF tier call (formhp_marlin_grouped.marlin_masked_moe's contract). ``strided`` (formhp-coldh2d-1031): the slots are a
    strided stack (the zero-copy assist's mapped host rows): the MMQ families only, dead lanes skipped."""
    why = check_block(arena, int(hidden_states.shape[-1]), strided)
    if why is not None:
        raise GgufArenaError(why)
    from flliper.srt.expfmt.entry import current_kind

    if float(current_kind().clamp) > 0.0 and not LIMIT:
        raise GgufArenaError(f"this boot's experts have an activation limit of {float(current_kind().clamp):g} and this kernel does not compute one")
    if add is not None and not out_fp32:
        raise GgufArenaError("an add needs out_fp32 (the host total)")
    if arith() == "llama" and int(ids_local.numel()) > 0 and tuple(ids_local.shape) == tuple(topk_weights.shape):
        from flliper.srt.expfmt.kernel_impl import gguf_fuse, gguf_routed, gguf_tiles

        if not strided and gguf_tiles.takes(hidden_states, arena.w13, arena.w2, arena.t1, arena.t3, arena.t2, ids_local):
            # a prompt's call, of any length: fp16 activations, only the lanes with an expert here, and the host does not wait
            out = gguf_tiles.run(hidden_states, arena.w13, arena.w2, arena.t1, arena.t2, ids_local, topk_weights, activation_limit(), 1.0 if routed_scaling_factor is None else float(routed_scaling_factor))
            if not out_fp32:
                return out.to(hidden_states.dtype)
            a = add() if callable(add) else add
            return out if a is None else out.add_(a)
        rows = 0 if strided else gguf_tiles.in_pieces(hidden_states, int(arena.num_experts), int(arena.inter), int(arena.t1), int(arena.t2), ids_local)
        if rows:                                                 # (that kernel does not serve, and the card's room is booked for it)
            out = torch.empty_like(hidden_states, dtype=torch.float32 if out_fp32 else hidden_states.dtype)
            for i in range(0, int(ids_local.shape[0]), rows):
                out[i:i + rows] = masked_moe(hidden_states[i:i + rows], arena, ids_local[i:i + rows], topk_weights[i:i + rows], routed_scaling_factor=routed_scaling_factor, out_fp32=out_fp32)
            a = add() if callable(add) else add
            return out if a is None else out.add_(a)
        if not strided and gguf_routed.takes(hidden_states, arena.w13, arena.w2, arena.t1, arena.t3, arena.t2, ids_local):
            # a decode round, or a short piece of a prompt as many of them, on a card that has shown these launches right: only the lanes with an expert here, whatever lies on place 0
            out = gguf_routed.rounds(hidden_states, arena.w13, arena.w2, arena.t1, arena.t2, ids_local, topk_weights, activation_limit(),
                                  1.0 if routed_scaling_factor is None else float(routed_scaling_factor))
            if not out_fp32:
                return out.to(hidden_states.dtype)
            a = add() if callable(add) else add                  # (after the experts, where the other chains evaluate it: it joins the shared expert's stream)
            return out if a is None else out + a.to(torch.float32)

        if gguf_fuse.fuse_active(hidden_states.device):  # formhp-ggufops-1031: the fused small-op chain (FLLIPER_FORMHP_GGUF_FUSE, default on)
            rsf = float(routed_scaling_factor) if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0 else None
            return _llama_fused(hidden_states, arena, ids_local, topk_weights, strided, rsf, out_fp32, add)
    ids = ids_local.to(torch.int32)
    live = ids >= 0
    weights = torch.where(live, topk_weights.float(), torch.zeros((), dtype=torch.float32, device=topk_weights.device))
    if arith() == "a16" and not strided:
        out = _a16(hidden_states, arena, ids, weights)
    else:
        safe = torch.where(live, ids, torch.zeros((), dtype=torch.int32, device=ids.device)).contiguous()
        out = _llama(hidden_states, arena, safe, weights, live=live, strided=strided)
    if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0:
        out = out * float(routed_scaling_factor)
    if out_fp32:
        a = add() if callable(add) else add
        part = out.to(torch.float32)
        return (part if a is None else part + a.to(torch.float32)).contiguous()
    return out.to(hidden_states.dtype)
