# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the CPU stage of every group format -- the row form "grouped-blk" and ONE parametric kernel
(layers/moe/csrc/formhp_grouped_blk.h; the tier engine runs it as its external row kernel KERNEL_EXT, csrc/formhp_grouped_cpu.cpp builds it).

Row form (the tier's [rows, C/64, B] geometry, B = ``blk_bytes``; the ggml rows are B = 36): a row of C values = C/64 blocks of
    64 codes (the record's bit stream, value j at bits [j*bits, ...)) | the scales of the block's groups as shipped (group < 64:
    64/group scales; group >= 64 / channel / block rows: the group's scale repeated in each of its blocks) | int-zp: their zero
    points (uint8) | act_order: one int16 of the matrix's g_idx (entry e in block e % nb of row e // nb; the scale / zero slots
    then hold the row's scales in GROUP order, slot k in block k // n_s -- the checkpoint's columns are not re-sorted, the group
    of value c is g_idx[c]) | pad to a multiple of 4.
A pure re-lay of the record (tests: record -> rows -> record is the identity, the kernel's weights are the record's w32 bit for bit).
The tier moves them as bytes through the ONE external-row-kernel mechanism of formhp_nvfp4_avx2.cpp (KERNEL_EXT, format word per
row, row sizes from the kernel's row_bytes -- introduced by the GGUF entry; grouped rows are FMT_WORD, type byte FHG_TYPE).

    cpu_refusal(d)                  None or why the CPU stage refuses d
    cpu_rows(d, gate, up, down)     -> GroupedCpuRows (the ExpertGGML duck type, fmt_word = the external kernel's word)
    register_ext(engine_lib, d)     the row functions -> the tier engine (formhp_set_ext_kernel, the GGUF entry's mechanism)
    records_from_cpu_rows(e, d)     -> (gate, up, down) records (exact inverse)
    projection_from_blocks(...)     the inverse on ANY device (the cold ring rebuilds records on the card)
    expert_forward / dequant_rows / matvec   the standalone kernel (tests, single experts)

Build: g++ -O3 -mavx2 -mfma -mf16c under ``nice -n 19`` (cached per source hash, like formhp_cpu_nvfp4_avx2); a host without
AVX2/FMA/F16C gets the scalar build of the same source (identical bits). Notaus: ``FLLIPER_FORMHP_GROUPED_CPU=0``.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from flliper.srt import formhp_cpu_lib_cache as _libs
from flliper.srt.expfmt.loaders.grouped_common import check_projection, group_of, scale_rows, torch_scale_dtype
from flliper.srt.expfmt.descriptor import FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.record import Projection

__all__ = ["FHG_NONE", "FMT_WORD_1", "FhgKind", "kind_struct", "kind_of_rows", "rows_n_ff", "shards_of_word", "word_for_shards", "rows_shards",
           "CSRC", "HDR", "BLK", "cpu_refusal", "geom", "nvfp4way_on", "q4_ok", "q4way_wanted", "q4way_active", "q4_geom", "q4_fmt_word",
           "row_fmt_word", "q4_blocks_from_projection", "q4_projection_from_blocks", "q4_cpu_rows", "q4_selftest", "desc_struct", "build_library", "lib", "blocks_from_projection",
           "projection_from_blocks", "cpu_rows", "records_from_cpu_rows", "expert_forward", "dequant_rows", "matvec",
           "cpu_layer_bytes", "store_layout"]

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "layers", "moe", "csrc")
CSRC = os.path.join(_CSRC_DIR, "formhp_grouped_cpu.cpp")
HDR = os.path.join(_CSRC_DIR, "formhp_grouped_blk.h")
_DET_EXP = os.path.join(_CSRC_DIR, "..", "formhp_csrc", "formhp_det_exp.h")
BLK = 64
_KIND = {"int-sym": 0, "int-zp": 1, "fp4-e2m1": 2, "fp8-e4m3": 3}
_SDT = {"float16": 0, "bfloat16": 1, "float32": 2, "float8_e8m0fnu": 3, "float8_e4m3fn": 4}
_SB = {0: 2, 1: 2, 2: 4, 3: 1, 4: 1}


def cpu_refusal(d: FormatDescriptor, cols: Optional[int] = None) -> Optional[str]:
    """None when the CPU stage computes ``d`` (and rows of ``cols`` values), else why not."""
    if os.environ.get("FLLIPER_FORMHP_GROUPED_CPU", "1").strip().lower() in ("0", "off", "false"):
        return "FLLIPER_FORMHP_GROUPED_CPU=0 (Notaus): the grouped CPU kernel is switched off"
    if d.number not in _KIND:
        return f"number kind {d.number}: not a group format"
    if d.scale_dtype not in _SDT:
        return f"scale dtype {d.scale_dtype}: the kernel decodes f16 / bf16 / f32 / e8m0 / e4m3"
    g = int(d.group_size)
    if g > 0 and not (BLK % g == 0 and g % 8 == 0 or g % BLK == 0):
        return f"group {g}: the 64-value blocks need a group that divides 64 (and is a multiple of 8) or a multiple of 64"
    if cols is not None and int(cols) % BLK:
        return f"rows of {cols} values: the CPU rows are 64-value blocks"
    if d.second_scale != "none":
        return (f"second scale {d.second_scale}: the tier's external row kernel contract carries no per-projection factor for "
                "gate / up (none of the group loaders produces one)")
    return None


def geom(d: FormatDescriptor) -> Tuple[int, int, int, int, int]:
    """(code_bytes, n_s, scale_bytes, zp_bytes, blk_bytes) of one 64-value block (formhp_grouped_blk.h ``fhg::geom``); act_order
    adds the block's int16 slot of the matrix's g_idx (:func:`gidx_off`)."""
    g = int(d.group_size)
    n_s = BLK // g if 0 < g < BLK else 1
    sb = _SB[_SDT[d.scale_dtype]]
    code = 8 * int(d.bits)
    zp = n_s if d.number == "int-zp" else 0
    return code, n_s, sb, zp, (code + n_s * sb + zp + (2 if d.act_order else 0) + 3) & ~3


def gidx_off(d: FormatDescriptor) -> int:
    """Byte offset of the act_order g_idx slot inside a block."""
    code, n_s, sb, zp, _B = geom(d)
    return code + n_s * sb + zp


class FhgDesc(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int32), ("bits", ctypes.c_int32), ("group", ctypes.c_int32), ("scale_dtype", ctypes.c_int32),
                ("zp_const", ctypes.c_int32), ("blk_bytes", ctypes.c_int32), ("act_order", ctypes.c_int32)]


class FhgKind(ctypes.Structure):
    """nemochonk-1219 (e1): mirror of ``struct FhgKind`` (formhp_grouped_blk.h): the expert kind the row kernel computes."""

    _fields_ = [("act", ctypes.c_int32), ("clamp", ctypes.c_float)]


_ACT = {"silu": 0, "clamped_relu2": 1}


def _kind(kind=None):
    """``kind`` or the boot's (``entry.current_kind``: gated SwiGLU before a boot)."""
    if kind is not None:
        return kind
    from flliper.srt.expfmt.entry import current_kind

    return current_kind()


def kind_struct(kind=None) -> FhgKind:
    k = _kind(kind)
    if str(k.activation) not in _ACT or _ACT[str(k.activation)] != (0 if k.gated else 1):
        raise FormatStageRefused(f"cpu refuses the expert kind {k.key}: the grouped row kernel computes gated SwiGLU or one first matrix "
                                 "with clamped ReLU^2")
    if k.gated and float(k.clamp) > 0.0:
        raise FormatStageRefused(f"cpu refuses the expert kind {k.key}: the grouped row kernel computes gated SwiGLU without an activation limit")
    return FhgKind(_ACT[str(k.activation)], float(k.clamp))


def desc_struct(d: FormatDescriptor) -> FhgDesc:
    why = cpu_refusal(d)
    if why:
        raise FormatStageRefused(f"cpu refuses {d.key}: {why}")
    return FhgDesc(_KIND[d.number], int(d.bits), max(0, int(d.group_size)), _SDT[d.scale_dtype], 1 << (int(d.bits) - 1), geom(d)[4],
                   1 if d.act_order else 0)


def _has_avx2() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((ln for ln in f if ln.startswith("flags")), "").split()
        return all(x in flags for x in ("avx2", "fma", "f16c"))
    except OSError:
        return False


def build_library(force: bool = False, scalar: Optional[bool] = None) -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise FormatStageRefused("cpu: g++ not found -- the grouped CPU kernel cannot be built")
    scalar = (not _has_avx2()) if scalar is None else bool(scalar)
    src = b"".join(open(p, "rb").read() for p in (CSRC, HDR, _DET_EXP))
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-ffp-contract=off"]
    flags += ["-DFHG_SCALAR"] if scalar else ["-mavx2", "-mfma", "-mf16c"]
    tag = hashlib.sha256(src + " ".join(flags).encode()).hexdigest()[:16]
    so = os.path.join(_libs.lib_dir(cxx), f"formhp_grouped_cpu_{tag}.so")
    if _libs.ready(so, force):
        return so
    tmp = so + f".tmp{os.getpid()}"
    nice = [shutil.which("nice"), "-n", "19"] if shutil.which("nice") else []
    subprocess.run([*nice, cxx, *flags, CSRC, "-o", tmp], check=True, capture_output=True)
    _libs.publish(tmp, so)
    return so


_LIBS: dict = {}
_LOCK = threading.Lock()


def lib(scalar: Optional[bool] = None) -> ctypes.CDLL:
    key = "scalar" if (scalar if scalar is not None else not _has_avx2()) else "avx2"
    with _LOCK:
        if key in _LIBS:
            return _LIBS[key]
        L = _libs.load(functools.partial(build_library, scalar=key == "scalar"))
        assert L.fhg_desc_size() == ctypes.sizeof(FhgDesc), "FhgDesc ABI drift"
        vp, ci, i64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
        L.fhg_blk_bytes.argtypes = [vp]
        L.fhg_dequant_rows.argtypes = [vp, vp, i64, ci, ci, ci, vp]
        L.fhg_matvec.argtypes = [vp, vp, i64, ci, cf, vp, i64, ci, vp, i64, ci, ci, ci]
        L.fhg_expert.argtypes = [vp, vp, vp, ci, ci, cf, cf, cf, vp, ci, vp, ci]
        L.fhg_set_boot_desc.argtypes = [vp]
        assert L.fhg_kind_size() == ctypes.sizeof(FhgKind), "FhgKind ABI drift"
        L.fhg_set_boot_kind.argtypes = [vp]
        L.fhg_expert_kind.argtypes = [vp, vp, vp, vp, ci, ci, cf, cf, cf, vp, ci, vp, ci]
        L.fhg_clamped_relu2.argtypes = [vp, vp, ctypes.c_longlong, cf]
        L.fhg_clamped_relu2.restype = None
        L.fhg_ext_row_bytes.argtypes = [ci, ctypes.c_longlong]
        L.fhg_ext_row_bytes.restype = ctypes.c_longlong
        _LIBS[key] = L
        return L


# ---- record <-> grouped-blk rows (torch, any device) ---------------------------------------------------------------------
def blocks_from_projection(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """One projection -> uint8 [R, C/64, B] CPU rows of the boot's row form (exact re-lay): the q4w16 rows of the NVFP4 way where that
    is active for ``d`` (:func:`q4way_active`), else grouped-blk."""
    if q4way_active(d):
        return q4_blocks_from_projection(d, p)
    return _grouped_blk_rows(d, p)


def _grouped_blk_rows(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """The grouped-blk rows of ``p`` whatever the boot's row form (the one-matrix kind's rows, the reference of the q4w16 self-test)."""
    r, c = check_projection(d, p)
    why = cpu_refusal(d, c)
    if why:
        raise FormatStageRefused(f"cpu refuses {d.key}: {why}")
    code, n_s, sb, zpb, B = geom(d)
    nb, g = c // BLK, group_of(d, c)
    dev = p.codes.device
    codes = p.codes.reshape(r, nb, code)
    # reshape(-1) first: a [R, 1] scale with stride(-1) != 1 counts as contiguous, so .contiguous() keeps it and the byte view
    # fails (int8 per-channel scales, conformance gate formhp-generic-1031)
    s = p.scales.reshape(-1).contiguous().view(torch.uint8).reshape(p.scales.shape[0], c // g, sb)
    if int(d.block_rows) > 1:
        s = s[torch.arange(r, device=dev) // int(d.block_rows)]
    parts = [codes]
    if d.act_order:
        # the row's scales / zeros in GROUP order over its blocks' slots (slot k = block k // n_s), the matrix's g_idx one
        # int16 per block (entry e in block e % nb of row e // nb) -- the checkpoint's columns stay where they are
        if r * nb < c:
            raise FormatStageRefused(f"cpu: act_order rows of {r} x {c}: the matrix's g_idx needs >= 64 rows to ride in them")
        ng, slots = c // g, nb * n_s
        sl = torch.zeros((r, slots, sb), dtype=torch.uint8, device=dev)
        sl[:, :ng] = s
        parts.append(sl.reshape(r, nb, n_s * sb))
        if zpb:
            zl = torch.zeros((r, slots), dtype=torch.uint8, device=dev)
            zl[:, :ng] = p.zeros.to(torch.uint8)
            parts.append(zl.reshape(r, nb, n_s))
        gi = torch.zeros(r * nb, dtype=torch.int16, device=dev)
        gi[:c] = p.g_idx.to(device=dev, dtype=torch.int16)
        parts.append(gi.view(torch.uint8).reshape(r, nb, 2))
    elif g >= BLK:
        gi = (torch.arange(nb, device=dev) * BLK) // g
        parts.append(s[:, gi, :].reshape(r, nb, sb))
        if zpb:
            parts.append(p.zeros[:, gi].reshape(r, nb, 1))
    else:
        parts.append(s.reshape(r, nb, n_s * sb))
        if zpb:
            parts.append(p.zeros.reshape(r, nb, n_s))
    pad = B - (code + n_s * sb + zpb + (2 if d.act_order else 0))
    if pad:
        parts.append(torch.zeros((r, nb, pad), dtype=torch.uint8, device=dev))
    return torch.cat([t.to(torch.uint8) for t in parts], -1).contiguous()


def projection_from_blocks(d: FormatDescriptor, blocks: torch.Tensor, factor: float = 1.0, *, validate: bool = True,
                           name: str = "") -> Projection:
    """uint8 [R, C/64, B] CPU rows -> the record (exact inverse of :func:`blocks_from_projection`; any device).
    ``validate=False`` skips the record checks (the cold ring: rows that were validated when they were built)."""
    if q4way_active(d):
        return q4_projection_from_blocks(d, blocks, factor, validate=validate, name=name)
    return _projection_from_grouped_blk(d, blocks, factor, validate=validate, name=name)


def _projection_from_grouped_blk(d: FormatDescriptor, blocks: torch.Tensor, factor: float = 1.0, *, validate: bool = True,
                                 name: str = "") -> Projection:
    """The record of grouped-blk rows whatever the boot's row form (the exact inverse of :func:`_grouped_blk_rows`; any device)."""
    code, n_s, sb, zpb, B = geom(d)
    r, nb = int(blocks.shape[0]), int(blocks.shape[1])
    if int(blocks.shape[2]) != B:
        raise FormatStageRefused(f"{name}: grouped-blk rows of {blocks.shape[2]} B per block, {d.key} has {B}")
    c = nb * BLK
    g = group_of(d, c)
    dev = blocks.device
    codes = blocks[..., :code].reshape(r, nb * code)
    sbytes = blocks[..., code:code + n_s * sb]
    zb = blocks[..., code + n_s * sb:code + n_s * sb + zpb]
    gidx = None
    if d.act_order:
        ng = c // g
        s = sbytes.reshape(r, nb * n_s, sb)[:, :ng]
        z = zb.reshape(r, nb * n_s)[:, :ng] if zpb else None
        o = code + n_s * sb + zpb
        gidx = blocks[..., o:o + 2].contiguous().view(torch.int16).reshape(r * nb)[:c].to(torch.int32)
    elif g >= BLK:
        gi = (torch.arange(c // g, device=dev) * g) // BLK
        s = sbytes[:, gi, :sb]
        z = zb[:, gi, 0] if zpb else None
    else:
        s = sbytes.reshape(r, c // g, sb)
        z = zb.reshape(r, c // g) if zpb else None
    if int(d.block_rows) > 1:
        s = s[:: int(d.block_rows)][: scale_rows(d, r)]
    scales = s.contiguous().view(torch_scale_dtype(d)).reshape(s.shape[0], c // g)
    p = Projection(codes.contiguous(), scales.contiguous(), float(factor), None if z is None else z.contiguous(),
                   None if gidx is None else gidx.contiguous())
    if validate:
        check_projection(d, p, name)
    return p


#: the type byte of grouped rows in the tier's format word (formhp_grouped_cpu.cpp FHG_TYPE; ggml types are < 0x40)
FHG_TYPE = 0xF0
FMT_WORD = (1 << 24) | FHG_TYPE | (FHG_TYPE << 8) | (FHG_TYPE << 16)
#: nemochonk-1219 (e1): the type byte of an ABSENT gate matrix (formhp_grouped_cpu.cpp FHG_NONE) and the format word of the rows of a
#: ONE-MATRIX expert kind: no gate rows (0 bytes), ``gu`` = the up rows alone, ``down`` as ever. The word is the rows' own statement
#: of their kind -- the tier engine sizes, copies and warms them from it (formhp_nvfp4_avx2.cpp ``ext_gate_absent``).
FHG_NONE = 0xF1
FMT_WORD_1 = (1 << 24) | FHG_NONE | (FHG_TYPE << 8) | (FHG_TYPE << 16)


def shards_of_word(word: int) -> int:
    """Matrices in the first GEMM of rows with format word ``word`` (1 = the gate type byte says absent, else 2)."""
    w = int(word)
    return 1 if ((w >> 24) & 1) and (w & 0xFF) == FHG_NONE else 2


def word_for_shards(d: FormatDescriptor, shards: int) -> int:
    """The format word of the boot's CPU rows of ``d`` for ``shards`` first matrices. The q4w16 rows of the NVFP4 way carry the W4A16
    driver's gate + up layout only: a one-matrix kind keeps grouped-blk rows (:func:`q4way_wanted` is False for it)."""
    if int(shards) == 1:
        return FMT_WORD_1
    return row_fmt_word(d)


def rows_shards(gu_rows: int, n_ff: int, what: str = "rows") -> int:
    """Matrices in the first GEMM read off the SHAPES: ``gu_rows`` rows of the first GEMM over ``n_ff`` = the second GEMM's columns
    (1 or 2; anything else is no expert of this format)."""
    sh, rem = divmod(int(gu_rows), max(1, int(n_ff)))
    if rem or sh not in (1, 2):
        raise FormatStageRefused(f"cpu: {what} with {gu_rows} first-GEMM rows over an intermediate of {n_ff}: neither [gate; up] nor one matrix")
    return sh


def rows_n_ff(e, d: Optional[FormatDescriptor] = None) -> int:
    """The intermediate size of the grouped-blk rows ``e`` off the DOWN rows (n_embd rows of n_ff / 64 blocks): the truth for either
    kind, whatever carrier holds the bytes (a plain ExpertGGML over a one-matrix expert's rows reports half)."""
    if d is None:
        from flliper.srt.expfmt.entry import current

        d = current().descriptor
    n_embd = int(e.n_embd)
    return int(e.down.numel()) // max(1, n_embd) // int(geom(d)[4]) * BLK


def kind_of_rows(e, kind=None):
    """The expert kind the rows ``e`` are computed with: the boot's (or ``kind``), checked against the rows' own word / shapes -- rows
    of one kind are never computed as the other."""
    k = _kind(kind)
    sh = rows_shards(int(e.gu.shape[0]), int(getattr(e, "n_ff", 0)) or rows_n_ff(e))
    if sh != int(k.shards):
        raise FormatStageRefused(f"cpu: rows of a {sh}-matrix first GEMM under the expert kind {k.key} ({k.shards} matrices)")
    return k


@dataclass
class GroupedCpuRows:
    """One expert in the CPU tier's grouped-blk row form, in the duck type of ``ExpertGGML`` / ``GgufCpuRows`` (the tier moves it
    as bytes): ``gu`` uint8 [2*n_ff, n_embd/64, B] gate rows then up rows, ``down`` uint8 [n_embd, n_ff/64, B]; ``fmt_word`` names
    the external row kernel (formhp_nvfp4_avx2.cpp KERNEL_EXT, registered by ``register_ext``); factors sg / su / sd = 1."""

    gu: torch.Tensor
    down: torch.Tensor
    n_embd: int
    n_ff: int
    sg: float = 1.0
    su: float = 1.0
    sd: float = 1.0
    #: formhp-awqway-1031: the tier's format word of these rows -- FMT_WORD (grouped-blk, the external kernel) or the q4w16 word of the
    #: NVFP4 way (:func:`q4_fmt_word`: bit 25, the W4A16 driver with its decoder)
    fmt: int = FMT_WORD

    @property
    def fmt_word(self) -> int:
        return int(self.fmt)

    def nbytes(self) -> int:
        return int(self.gu.numel() + self.down.numel())

    @property
    def shards(self) -> int:
        """nemochonk-1219 (e1): matrices in the first GEMM (2 = gate rows then up rows, 1 = the up rows alone), read off the rows."""
        return rows_shards(int(self.gu.shape[0]), int(self.n_ff))

    def with_buffers(self, gu: torch.Tensor, down: torch.Tensor) -> "GroupedCpuRows":
        return GroupedCpuRows(gu.view(self.gu.shape), down.view(self.down.shape), self.n_embd, self.n_ff, self.sg, self.su, self.sd,
                              self.fmt)


def cpu_rows(d: FormatDescriptor, gate: Optional[Projection], up: Projection, down: Projection) -> GroupedCpuRows:
    """One expert -> its grouped-blk CPU rows (gu = [gate; up] rows). nemochonk-1219 (e1): ``gate`` None = a ONE-MATRIX expert
    (gu = the up rows alone, format word :data:`FMT_WORD_1`) -- always grouped-blk rows (the q4w16 rows of the NVFP4 way are the
    W4A16 driver's gate + up layout)."""
    if gate is None:
        ub, db = _grouped_blk_rows(d, up), _grouped_blk_rows(d, down)
        if int(db.shape[1]) * BLK != int(ub.shape[0]) or int(db.shape[0]) != int(ub.shape[1]) * BLK:
            raise FormatStageRefused(f"cpu: expert shapes up {tuple(ub.shape)} down {tuple(db.shape)} do not chain")
        return GroupedCpuRows(ub.contiguous(), db, int(ub.shape[1]) * BLK, int(ub.shape[0]), fmt=FMT_WORD_1)
    gb, ub, db = (blocks_from_projection(d, p) for p in (gate, up, down))
    if gb.shape != ub.shape or int(db.shape[1]) * BLK != int(gb.shape[0]) or int(db.shape[0]) != int(gb.shape[1]) * BLK:
        raise FormatStageRefused(f"cpu: expert shapes gate {tuple(gb.shape)} up {tuple(ub.shape)} down {tuple(db.shape)} do not chain")
    return GroupedCpuRows(torch.cat([gb, ub], 0).contiguous(), db, int(gb.shape[1]) * BLK, int(gb.shape[0]), fmt=row_fmt_word(d))


def records_from_cpu_rows(e, d: Optional[FormatDescriptor] = None) -> Tuple[Optional[Projection], Projection, Projection]:
    """CPU rows -> (gate, up, down) records (exact inverse of :func:`cpu_rows`); nemochonk-1219 (e1): (None, up, down) for the rows of
    a one-matrix expert (read off the rows' shapes)."""
    if d is None:
        from flliper.srt.expfmt.entry import current

        d = current().descriptor
    B = geom(d)[4]                     # grouped-blk's block bytes = the q4w16 block's for every descriptor that has both
    n_ff = rows_n_ff(e, d)             # off the down rows: right for either kind and for a plain carrier of the bytes
    sh = rows_shards(int(e.gu.numel()) // ((int(e.n_embd) // BLK) * B), n_ff)
    if sh == 1:
        return (None, _projection_from_grouped_blk(d, e.gu.reshape(n_ff, -1, B), e.su, name="up"),
                _projection_from_grouped_blk(d, e.down.reshape(int(e.n_embd), -1, B), e.sd, name="down"))
    gu = e.gu.reshape(2 * n_ff, -1, geom(d)[4])
    return (projection_from_blocks(d, gu[:n_ff], e.sg, name="gate"), projection_from_blocks(d, gu[n_ff:], e.su, name="up"),
            projection_from_blocks(d, e.down.reshape(int(e.n_embd), -1, geom(d)[4]), e.sd, name="down"))


def register_ext(engine_lib, d: FormatDescriptor, kind=None) -> int:
    """Hand this library's row functions to the tier engine (formhp_set_ext_kernel: gu, rows_dot, row_bytes, arith) after setting
    the boot descriptor and the boot's expert kind (nemochonk-1219 (e1)); returns the block size. The engine then runs KERNEL_EXT on
    every row whose format word is FMT_WORD (gate + up rows) / FMT_WORD_1 (the up rows alone)."""
    G = lib()
    ds = desc_struct(d)
    rc = int(G.fhg_set_boot_desc(ctypes.byref(ds)))
    if rc != int(ds.blk_bytes):
        raise FormatStageRefused(f"cpu: grouped kernel refused the descriptor {d.key} (block {rc} != {ds.blk_bytes})")
    ks = kind_struct(kind)
    if int(G.fhg_set_boot_kind(ctypes.byref(ks))) != int(ks.act):
        raise FormatStageRefused(f"cpu: grouped kernel refused the expert kind {_kind(kind).key}")
    cast = lambda f: ctypes.cast(f, ctypes.c_void_p)  # noqa: E731
    engine_lib.formhp_set_ext_kernel(cast(G.fhg_ext_gu_rows), cast(G.fhg_ext_rows_dot), cast(G.fhg_ext_row_bytes), 0)
    return rc


def selftest(d: FormatDescriptor, seed: int = 30, kind=None) -> Tuple[bool, str]:
    """The CPU stage's boot self-test for descriptor ``d``: a synthetic expert (n_embd 512, n_ff 256, every code) -> rel-L2 vs the
    float64 oracle of the records < 1e-5 and bit-equal across token groupings. CPU only, a few ms. nemochonk-1219 (e1): of the
    boot's expert KIND (``kind`` None) -- a one-matrix boot tests the kernel it serves with (:func:`_selftest_one`)."""
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    k = _kind(kind)
    if not k.gated:
        return _selftest_one(d, k, seed)
    g = torch.Generator().manual_seed(int(seed))
    recs = [synthetic_record(d, r, c, g) for r, c in ((256, 512), (256, 512), (512, 256))]
    gb, ub, db = (_grouped_blk_rows(d, p) for p in recs)   # formhp-awqway-1031: this library's kernel reads grouped-blk rows
    e = GroupedCpuRows(torch.cat([gb, ub], 0).contiguous(), db, 512, 256)
    x = torch.randn(5, 512, generator=g)
    x[:, 7] *= 40.0
    x = x.to(torch.bfloat16).float()
    gv, uv = gcm.matvec_f64(d, recs[0], x), gcm.matvec_f64(d, recs[1], x)
    ref = gcm.matvec_f64(d, recs[2], gv / (1 + torch.exp(-gv)) * uv)
    out = expert_forward(e, x, d)
    rel = float((out.double() - ref).norm() / ref.norm())
    for t in range(x.shape[0]):
        if not torch.equal(expert_forward(e, x[t:t + 1], d).view(torch.int32), out[t:t + 1].view(torch.int32)):
            return False, f"token {t} alone differs from its group"
    return rel < 1e-5, f"grouped {d.key} rel_l2_vs_fp64={rel:.2e} (bound 1e-05) token groups bit-equal"


def _selftest_one(d: FormatDescriptor, kind, seed: int) -> Tuple[bool, str]:
    """nemochonk-1219 (e1): the self-test of the ONE-MATRIX kind -- (a) the first GEMM against the float64 oracle of the record
    (rel-L2 < 1e-5), (b) the kernel's activation on its own pre-activation equal to :func:`grouped_common.clamped_relu2_f32` BIT FOR
    BIT, (c) the whole expert against the float64 oracle taking its rounding decisions from the kernel's pre-activation (< 1e-5),
    (d) bit-equal across token groupings. The inputs reach both sides of the clamp (|u| from ~0 to several clamp scales)."""
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    g = torch.Generator().manual_seed(int(seed))
    up, down = synthetic_record(d, 256, 512, g), synthetic_record(d, 512, 256, g)
    e = cpu_rows(d, None, up, down)
    x = torch.randn(5, 512, generator=g)
    x[:, 7] *= 40.0
    x[3] *= float(kind.clamp) * 8.0          # one token deep in the tanh's flat part
    x[4] *= 1e-3                             # one token in its linear part
    x = x.to(torch.bfloat16).float()
    pre = matvec(d, up, x)                   # the kernel's own first GEMM (fhg_matvec = the rows' dot of u_rows)
    ref_pre = gcm.matvec_f64(d, up, x)
    rel_pre = float((pre.double() - ref_pre).norm() / ref_pre.norm())
    act = torch.empty_like(pre)
    lib().fhg_clamped_relu2(pre.data_ptr(), act.data_ptr(), int(pre.numel()), float(kind.clamp))
    want = gcm.clamped_relu2_f32(pre, float(kind.clamp))
    if not torch.equal(act.view(torch.int32), want.view(torch.int32)):
        bad = int((act.view(torch.int32) != want.view(torch.int32)).sum())
        return False, f"grouped {d.key} kind {kind.key}: {bad} of {act.numel()} activations differ from clamped_relu2_f32"
    out = expert_forward(e, x, d, kind=kind)
    ref = gcm.expert_forward_f64(d, kind, None, up, down, x, pre32=pre)
    rel = float((out.double() - ref).norm() / ref.norm())
    for t in range(x.shape[0]):
        if not torch.equal(expert_forward(e, x[t:t + 1], d, kind=kind).view(torch.int32), out[t:t + 1].view(torch.int32)):
            return False, f"token {t} alone differs from its group"
    return (rel < 1e-5 and rel_pre < 1e-5), (f"grouped {d.key} kind {kind.key} rel_l2_vs_fp64={rel:.2e} first_gemm={rel_pre:.2e} "
                                                f"(bound 1e-05) activation bit-equal to its definition, token groups bit-equal")


def synthetic_record(d: FormatDescriptor, rows: int, cols: int, g: torch.Generator) -> Projection:
    """A random record of descriptor ``d`` (every code; scales small enough for a SwiGLU in range)."""
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    b = int(d.bits)
    gs = cols if d.group_size < 0 else int(d.group_size)
    if d.number == "fp8-e4m3":
        q = torch.randint(0, 256, (rows, cols), generator=g)
        q = torch.where((q & 0x7F) == 0x7F, q - 1, q).to(torch.uint8)
    else:
        q = torch.randint(0, 1 << b, (rows, cols), generator=g).to(torch.uint8)
    sr = gcm.scale_rows(d, rows)
    if d.scale_dtype == "float8_e8m0fnu":
        s = torch.randint(118, 128, (sr, cols // gs), generator=g).to(torch.uint8).view(torch.float8_e8m0fnu)
    elif d.scale_dtype == "float8_e4m3fn":
        s = (torch.rand((sr, cols // gs), generator=g) * 0.05 + 0.002).to(torch.float8_e4m3fn)
    else:
        s = (torch.rand((sr, cols // gs), generator=g) * 0.02 + 0.001).to(getattr(torch, d.scale_dtype))
    z = torch.randint(0, 1 << b, (rows, cols // gs), generator=g).to(torch.uint8) if d.number == "int-zp" else None
    gi = None
    if d.act_order:   # GPTQ desc_act: groups over a column permutation (every group exactly gs columns)
        perm = torch.randperm(cols, generator=g)
        gi = torch.empty(cols, dtype=torch.int32)
        gi[perm] = torch.arange(cols, dtype=torch.int32) // gs
    return gcm.make_projection(d, gcm.pack_bitstream(q, b), s, zeros=z, g_idx=gi)


# ---- the standalone kernel --------------------------------------------------------------------------------------------------
def _f32(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().to("cpu", torch.float32).contiguous()
    return x.unsqueeze(0) if x.dim() == 1 else x


def expert_forward(e, x: torch.Tensor, d: Optional[FormatDescriptor] = None, nthreads: int = 1,
                   scalar: Optional[bool] = None, kind=None) -> torch.Tensor:
    """One expert's rows ``e`` on fp32 activations -> fp32 [T, n_embd] through the standalone kernel. nemochonk-1219 (e1): of the
    boot's expert kind (or ``kind``), which must be the kind the rows are of (:func:`kind_of_rows`)."""
    if d is None:
        from flliper.srt.expfmt.entry import current

        d = current().descriptor
    ds = desc_struct(d)
    ks = kind_struct(kind_of_rows(e, kind))
    xf = _f32(x)
    n_embd, n_ff = int(e.n_embd), int(e.n_ff)
    out = torch.empty((xf.shape[0], n_embd), dtype=torch.float32)
    rc = lib(scalar).fhg_expert_kind(ctypes.byref(ds), ctypes.byref(ks), e.gu.data_ptr(), e.down.data_ptr(), n_embd, n_ff, float(e.sg),
                                     float(e.su), float(e.sd), xf.data_ptr(), int(xf.shape[0]), out.data_ptr(), int(nthreads))
    if rc != 0:
        raise FormatStageRefused(f"cpu: the grouped kernel refused the expert kind {_kind(kind).key}")
    return out


def dequant_rows(d: FormatDescriptor, p: Projection, scalar: Optional[bool] = None) -> torch.Tensor:
    """The kernel's fp32 weights [R, C] (factor not applied)."""
    b = _grouped_blk_rows(d, p).cpu()   # formhp-awqway-1031: this library's kernel reads grouped-blk rows
    ds = desc_struct(d)
    r, nb, B = (int(x) for x in b.shape)
    out = torch.empty((r, nb * BLK), dtype=torch.float32)
    lib(scalar).fhg_dequant_rows(ctypes.byref(ds), b.data_ptr(), nb * B, nb * BLK, 0, r, out.data_ptr())
    return out


def matvec(d: FormatDescriptor, p: Projection, x: torch.Tensor, nthreads: int = 1, scalar: Optional[bool] = None) -> torch.Tensor:
    b = _grouped_blk_rows(d, p).cpu()   # formhp-awqway-1031: this library's kernel reads grouped-blk rows
    ds = desc_struct(d)
    r, nb, B = (int(v) for v in b.shape)
    xf = _f32(x)
    y = torch.empty((xf.shape[0], r), dtype=torch.float32)
    lib(scalar).fhg_matvec(ctypes.byref(ds), b.data_ptr(), nb * B, nb * BLK, float(p.factor), xf.data_ptr(), int(xf.shape[1]),
                           int(xf.shape[0]), y.data_ptr(), r, 0, r, int(nthreads))
    return y


def cpu_layer_bytes(d: FormatDescriptor, hidden: int, inter: int, shards: Optional[int] = None) -> int:
    """Bytes ONE expert of ONE layer occupies in the CPU store (grouped-blk rows). nemochonk-1219 (e1): ``shards`` matrices in the
    first GEMM (None = the boot's expert kind: 2 = gate + up rows, 1 = the up rows alone)."""
    B = geom(d)[4]
    sh = int(_kind().shards) if shards is None else int(shards)
    return int((sh * inter * (hidden // BLK) + hidden * (inter // BLK)) * B)


def store_layout(d: FormatDescriptor) -> str:
    """The CPU store's layout tag (part of its key): a store written in one row form is never read in the other (formhp-awqway-1031:
    the q4w16 rows of the NVFP4 way get their own tag -- the first boot of that form rebuilds the store once from the checkpoint)."""
    if q4way_active(d):
        return f"formhp-cpu-q4w16/{d.key}/1"
    return f"formhp-cpu-grouped-blk/{d.key}/1"


def store_layout_wanted(d: FormatDescriptor) -> str:
    """The store tag the format entry of ``d`` declares (``grouped.make_entry``, before it becomes the boot's format)."""
    return f"formhp-cpu-q4w16/{d.key}/1" if q4way_wanted(d) else f"formhp-cpu-grouped-blk/{d.key}/1"


# =====================================================================================================================================
# formhp-awqway-1031: the 4-bit integer group formats (AWQ / GPTQ int4) on the NVFP4 way -- row form "q4w16"
# =====================================================================================================================================
# every format takes exactly the NVFP4 ways (C++ swap, GIL-free, cold ring, CPU W4A16); a side way per format is a defect.
# The q4w16 block is the ggml NVFP4 block's shape with the group format's header: [scales as shipped (NS x SB) | int-zp zeros (NS
# uint8) | pad to 4] then the 32 code bytes in the NVFP4 ggml nibble order (``nvfp4_expert_layouts.native_to_ggml``: byte 8m + i =
# value 16m + i low, 16m + 8 + i high). The record's 4-bit code stream (value 2j low nibble) IS the NVFP4 native code layout, so the
# codes are the same permutation NVFP4 uses; the header bytes are the checkpoint's own (nothing requantised). B equals grouped-blk's B
# for every such descriptor (both round code + header to 4), so plan / store / ring bytes do not move. The CPU kernel is the W4A16
# driver of formhp_nvfp4_avx2.cpp (DecQ4, format word bit 25), bit-equal to formhp_grouped_blk.h's.
NVFP4WAY_ENV = "FLLIPER_FORMHP_GROUPED_NVFP4WAY"
#: the stages of the NVFP4 way that are wired for the q4w16 rows. The row form is activated only when EVERY reader of the CPU rows
#: reads it -- CPU tier (part 1), card <-> rows layout kernels, swap units, cold ring, zero-copy row kernel (part 2): all wired.
Q4WAY_STAGES_READY = True
Q4_GROUPS = (-1, 32, 64, 128)   # the Marlin int groups (channel / 32 / 64 / 128) -- the arena of the same way computes them
_Q4_SDT = {"float16": 0, "bfloat16": 1, "float32": 2}


def nvfp4way_on() -> bool:
    """``FLLIPER_FORMHP_GROUPED_NVFP4WAY`` (default on): the 4-bit integer group formats take the NVFP4 way (q4w16 rows). 0 = grouped-blk
    rows and the format's own converters (the way of before)."""
    return str(os.environ.get(NVFP4WAY_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def q4_ok(d: Optional[FormatDescriptor]) -> bool:
    """``d`` is a descriptor the q4w16 row form carries: int-sym / int-zp 4 bit, Marlin groups, f16 / bf16 / f32 scales, no act_order,
    no second level, per-row groups."""
    return (d is not None and d.number in ("int-sym", "int-zp") and int(d.bits) == 4 and not d.act_order and d.second_scale == "none"
            and int(d.block_rows) <= 1 and d.scale_dtype in _Q4_SDT and int(d.group_size) in Q4_GROUPS)


def q4way_wanted(d: Optional[FormatDescriptor]) -> bool:
    """``d``'s boot would run on the NVFP4 way (q4w16 rows): switch on, descriptor carried, every stage wired -- what the format entry
    of ``d`` declares (``grouped.make_entry``: layout kernels, store tag) before it becomes the boot's format. nemochonk-1219 (e1):
    only for gated experts -- the W4A16 driver and the NVFP4 layout kernels read gate + up rows; a one-matrix kind keeps the
    grouped-blk rows and the format's own converters."""
    return bool(Q4WAY_STAGES_READY) and nvfp4way_on() and q4_ok(d) and bool(_kind().gated)


def q4way_active(d: Optional[FormatDescriptor]) -> bool:
    """The boot's CPU rows of ``d`` are q4w16 (the NVFP4 way): :func:`q4way_wanted` and ``d`` is the boot's format (the grouped entry is
    the current expert format with this descriptor). A descriptor that is not the boot's (tools, tests of the grouped-blk kernel) keeps
    grouped-blk rows."""
    if not q4way_wanted(d):
        return False
    from flliper.srt.expfmt.entry import _CURRENT

    return _CURRENT is not None and _CURRENT.name == "grouped" and _CURRENT.descriptor == d


def q4_geom(d: FormatDescriptor) -> Tuple[int, int, int, int, int]:
    """(header bytes H, scales per block n_s, scale bytes sb, zero-point bytes zpb, block bytes B) of a q4w16 block."""
    g = int(d.group_size)
    n_s = 2 if g == 32 else 1
    sb = _SB[_SDT[d.scale_dtype]]
    zpb = n_s if d.number == "int-zp" else 0
    h = (n_s * sb + zpb + 3) & ~3
    return h, n_s, sb, zpb, h + 32


def q4_fmt_word(d: FormatDescriptor) -> int:
    """The tier's format word of q4w16 rows of ``d`` (formhp_nvfp4_avx2.cpp ``fmt_q4``): bit 25 | block bytes | decoder word << 8."""
    h, n_s, sb, zpb, B = q4_geom(d)
    dec = _Q4_SDT[d.scale_dtype] | (4 if n_s == 2 else 0) | (8 if zpb else 0)
    return (1 << 25) | int(B) | (dec << 8)


def row_fmt_word(d: FormatDescriptor) -> int:
    """The format word of the boot's CPU rows of ``d``: q4w16 where active, else grouped-blk's external-kernel word."""
    return q4_fmt_word(d) if q4way_active(d) else FMT_WORD


def _q4_check(d: FormatDescriptor, cols: int) -> None:
    if not q4_ok(d):
        raise FormatStageRefused(f"cpu: {d.key} is no q4w16 descriptor (int-sym / int-zp 4 bit, groups {Q4_GROUPS}, no act_order)")
    g = group_of(d, cols)
    if cols % BLK or (g != 32 and g % BLK):
        raise FormatStageRefused(f"cpu: q4w16 rows of {cols} values with group {g}: 64-value blocks need group 32 or a multiple of 64")


def q4_blocks_from_projection(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """One projection -> uint8 [R, C/64, B] q4w16 rows (exact re-lay; any device)."""
    r, c = check_projection(d, p)
    _q4_check(d, c)
    h, n_s, sb, zpb, B = q4_geom(d)
    nb, g = c // BLK, group_of(d, c)
    dev = p.codes.device
    w = p.codes.reshape(r, c // 2)
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(r, nb, 4, 16)
    qs = (nib[..., :8] | (nib[..., 8:] << 4)).reshape(r, nb, 32)
    s = p.scales.reshape(-1).contiguous().view(torch.uint8).reshape(r, c // g, sb)
    if g == 32:
        parts = [s.reshape(r, nb, 2 * sb)]
        if zpb:
            parts.append(p.zeros.to(torch.uint8).reshape(r, nb, 2))
    else:
        gi = (torch.arange(nb, device=dev) * BLK) // g
        parts = [s[:, gi, :].reshape(r, nb, sb)]
        if zpb:
            parts.append(p.zeros.to(torch.uint8)[:, gi].reshape(r, nb, 1))
    pad = h - (n_s * sb + zpb)
    if pad:
        parts.append(torch.zeros((r, nb, pad), dtype=torch.uint8, device=dev))
    parts.append(qs)
    return torch.cat([t.to(torch.uint8) for t in parts], -1).contiguous()


def q4_projection_from_blocks(d: FormatDescriptor, blocks: torch.Tensor, factor: float = 1.0, *, validate: bool = True,
                              name: str = "") -> Projection:
    """uint8 [R, C/64, B] q4w16 rows -> the record (exact inverse of :func:`q4_blocks_from_projection`; any device)."""
    h, n_s, sb, zpb, B = q4_geom(d)
    r, nb = int(blocks.shape[0]), int(blocks.shape[1])
    if int(blocks.shape[2]) != B:
        raise FormatStageRefused(f"{name}: q4w16 rows of {blocks.shape[2]} B per block, {d.key} has {B}")
    c = nb * BLK
    _q4_check(d, c)
    g = group_of(d, c)
    qs = blocks[..., h:h + 32].reshape(r, nb, 4, 8)
    nib = torch.cat((qs & 0xF, qs >> 4), dim=-1).reshape(r, nb * 64)
    codes = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    if g == 32:
        sbytes = blocks[..., :2 * sb].reshape(r, c // g, sb)
        z = blocks[..., 2 * sb:2 * sb + 2].reshape(r, c // g) if zpb else None
    else:
        first = (torch.arange(c // g, device=blocks.device) * g) // BLK
        sbytes = blocks[:, first, :sb]
        z = blocks[:, first, sb] if zpb else None
    scales = sbytes.contiguous().view(torch_scale_dtype(d)).reshape(r, c // g)
    pr = Projection(codes, scales.contiguous(), float(factor), None if z is None else z.contiguous(), None)
    if validate:
        check_projection(d, pr, name)
    return pr


def q4_cpu_rows(d: FormatDescriptor, gate: Projection, up: Projection, down: Projection) -> GroupedCpuRows:
    """One expert -> its q4w16 CPU rows (whatever the switch says: tests, the self-test)."""
    gb, ub, db = (q4_blocks_from_projection(d, p) for p in (gate, up, down))
    return GroupedCpuRows(torch.cat([gb, ub], 0).contiguous(), db, int(gb.shape[1]) * BLK, int(gb.shape[0]), fmt=q4_fmt_word(d))


def q4_selftest(d: FormatDescriptor, seed: int = 31) -> Tuple[bool, str]:
    """The NVFP4 way's CPU self-test for ``d``: a synthetic expert through the W4A16 driver on q4w16 rows must equal the grouped-blk
    kernel on the same record BIT FOR BIT (and itself across token groupings). CPU only, a few ms."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    g = torch.Generator().manual_seed(int(seed))
    recs = [synthetic_record(d, r, c, g) for r, c in ((256, 512), (256, 512), (512, 256))]
    gu, ub, db = (_grouped_blk_rows(d, p) for p in recs)
    ref_rows = GroupedCpuRows(torch.cat([gu, ub], 0).contiguous(), db, 512, 256)
    q4 = q4_cpu_rows(d, *recs)
    x = torch.randn(5, 512, generator=g)
    x[:, 7] *= 40.0
    x = x.to(torch.bfloat16).float()
    ref = expert_forward(ref_rows, x, d)
    out = k.expert_forward_q4(q4, x)
    if not torch.equal(out.view(torch.int32), ref.view(torch.int32)):
        bad = int((out.view(torch.int32) != ref.view(torch.int32)).sum())
        return False, f"q4w16 {d.key}: {bad} of {out.numel()} outputs differ from the grouped-blk kernel"
    for t in range(x.shape[0]):
        if not torch.equal(k.expert_forward_q4(q4, x[t:t + 1]).view(torch.int32), out[t:t + 1].view(torch.int32)):
            return False, f"q4w16 {d.key}: token {t} alone differs from its group"
    return True, f"q4w16 {d.key} bit-equal to the grouped-blk kernel, token groups bit-equal"
