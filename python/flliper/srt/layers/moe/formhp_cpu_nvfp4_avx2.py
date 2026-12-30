# SPDX-License-Identifier: Apache-2.0
"""Form-B CPU tier, primary path: Basalt's AVX2 NVFP4 expert kernel (ggml block layout, q8 activations).

The decision (25.10., variant (a)): Marlin stays resident on all GPUs; the CPU tier holds cold experts in the ggml
NVFP4 block layout and computes them with Basalt's AVX2 kernel (jesdga95/basalt @ 5ef17e2,
src/kernels/cpu/nvfp4_avx2.cpp, MIT; notice in ``csrc/formhp_nvfp4_avx2.cpp``) on Q8_0 activations. The kt-kernel
mapping of WP5 (:mod:`flliper.srt.layers.moe.formhp_cpu_nvfp4`) stays as the documented secondary path.

What lives here: the build/load of the small C++ extension (g++ -mavx2 -mfma, ctypes, no torch headers), the
``ExpertGGML`` container, builders that start from the *existing* bit-exact converters in
:mod:`flliper.srt.layers.quantization.nvfp4_expert_layouts` (no converter is written here), and single-thread /
batched expert forwards. The per-CCD worker pools are in :mod:`flliper.srt.layers.moe.formhp_cpu_tier`.

Arithmetic (formhp-cpuw4a16-1029, experts compute W4A16 everywhere, no int8 activations) --
the DEFAULT kernel is W4A16 (``KERNEL_W4A16``): the activations stay fp32 (bf16 x widened exactly; the SwiGLU
intermediate is never rounded), every weight is decoded to its EXACT fp32 value (doubled E2M1 code x UE4M3 half-value
scale) and the dot is an fp32 FMA chain in one fixed order (``csrc/formhp_nvfp4_avx2.cpp`` rows_dot_w16; the
zero-copy assist mirrors it bit for bit). The per-expert global scale (``weight_scale_2``) multiplies the row sum.
The only error source against the float64 oracle is fp32 accumulation. Technique: kt-kernel (ktransformers PR #2176,
Apache-2.0: LUT-decoded E2M1, fp32 activations, FMA) on this tier's ggml block layout.

The Q8_0 kernels (Basalt, == ggml_vec_dot_nvfp4_q8_0: int8 x int8 dot per 16-value sub-block, Q8_0 activations re-
quantised between gate/up and down) stay selectable for the W4A16-vs-int8 measurement: ``FLLIPER_FORMHP_CPU_ARITH=q8`` (legacy ``FLLIPER_FORMHP_CPU_W4A16=0``; then
``FLLIPER_FORMHP_CPU_KERNEL`` 0 = Basalt as adopted, 1 = fast path). :func:`tier_kernel` is the ONE place that decides
the arithmetic of the process (the CPU tier's knob, :func:`expert_forward_single`, the zero-copy assist's ``a16``, and
whether the prefill CPU share may run at all); its first call runs the W4A16 self-test and logs ``FORMHP-CPU-W4A16``.

formhp-minachist-1029: the routed experts may instead be INT4 symmetric group-128 (compressed-tensors, the Minachist
export; :mod:`flliper.srt.formhp_expert_format` names the boot's format). Their CPU blocks are ``ggml-i4`` (the SAME 36-byte
container, bytes 0..3 = the fp32 group scale, value = (nibble - 8) * scale, sg = su = sd = 1;
:mod:`flliper.srt.layers.quantization.int4_expert_layouts`) and they run ``KERNEL_W4A16_I4`` -- the W4A16 kernel with the
i4 block decode, same drivers, same fixed FMA order. There is NO Q8_0 arithmetic for ggml-i4 blocks (the Q8 kernels decode
NVFP4 only, and int8 activations are below the precision rule), so under INT4 a disabled or failed W4A16 path
raises :class:`FormhpCpuInt4Unavailable` (the boot refuses by name) instead of falling back.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import contextlib
import contextvars
import ctypes
import dataclasses
import math
import hashlib
import threading
import os
import logging
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_cpu_lib_cache as _libs
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

_MOE_DIR = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(_MOE_DIR, "csrc", "formhp_nvfp4_avx2.cpp")
# the source includes the door poller header (FormhpTierCall, the tier entry-point ABI): part of the cache key
CSRC_DEPS = (
    os.path.join(_MOE_DIR, "formhp_csrc", "formhp_door_poller.hpp"),
    os.path.join(_MOE_DIR, "formhp_csrc", "formhp_door_common.h"),
    os.path.join(_MOE_DIR, "formhp_door_protocol.h"),
    os.path.join(_MOE_DIR, "formhp_csrc", "formhp_det_exp.h"),  # formhp-zca16-1029: the shared SwiGLU exp
)
CXXFLAGS = ["-O3", "-mavx2", "-mfma", "-mf16c", "-std=c++20", "-shared", "-fPIC", "-pthread"]
GGML_BLOCK_VALUES = 64
GGML_BLOCK_BYTES = 36
Q8_BLOCK_VALUES = 32
Q8_BLOCK_BYTES = 34
#: kernel knob values (Knobs::kernel in the C++ source): 0 = Basalt Q8_0 as adopted, 1 = fast Q8_0, 2 = W4A16 (default),
#: 3 = W4A16 on ggml-i4 blocks (INT4 g128 checkpoints, formhp-minachist-1029)
KERNEL_Q8_BASALT, KERNEL_Q8_FAST, KERNEL_W4A16, KERNEL_W4A16_I4 = 0, 1, 2, 3
#: formhp-expfmt-gguf-1030: an external row kernel registered at run time (the GGUF library: ggml quantize_row_q8_* + vec_dot on the
#: checkpoint's ggml blocks); rows carry a format word (bit 24 + the three ggml types), see :func:`fmt_word`
KERNEL_EXT = 4
#: the kernels whose arithmetic is W4A16 (fp32 activations; the prefill CPU share, PFHYB and the ZC a16 key on it)
W4A16_KERNELS = (KERNEL_W4A16, KERNEL_W4A16_I4)
MARK_W4A16 = "FORMHP-CPU-W4A16"


class FormhpCpuInt4Unavailable(RuntimeError):
    """formhp-minachist-1029: the boot's experts are INT4 g128 but the CPU tier cannot compute them W4A16 (switched off, or the
    i4 self-test failed). There is no fall-back: the Q8_0 kernels decode NVFP4 blocks only (wrong arithmetic on ggml-i4) and int8
    activations are below the precision rule -- the boot refuses by this name."""

logger = logging.getLogger(__name__)


def cpu_has_avx2() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((l for l in f if l.startswith("flags")), "")
        return all(x in flags.split() for x in ("avx2", "fma", "f16c"))
    except OSError:
        return False


def _cache_dir(cxx: str) -> str:
    """The CPU libraries' one directory, bound to the compiler (formhp_cpu_lib_cache)."""
    return _libs.lib_dir(cxx)


_LIB: Optional[ctypes.CDLL] = None


class Item(ctypes.Structure):
    """Mirror of ``struct Item`` in the C++ source (checked against formhp_item_size())."""

    _fields_ = [
        ("gu", ctypes.c_void_p), ("down", ctypes.c_void_p), ("x", ctypes.c_void_p), ("out", ctypes.c_void_p),
        ("sg", ctypes.c_float), ("su", ctypes.c_float), ("sd", ctypes.c_float),
        ("n_embd", ctypes.c_int32), ("n_ff", ctypes.c_int32), ("nt", ctypes.c_int32), ("pad", ctypes.c_int32),
    ]


class ExpertRef(ctypes.Structure):
    """Mirror of ``struct ExpertRef`` (door adapter table entry; ``gu == NULL`` = absent)."""

    _fields_ = [
        ("gu", ctypes.c_void_p), ("down", ctypes.c_void_p),
        ("sg", ctypes.c_float), ("su", ctypes.c_float), ("sd", ctypes.c_float),
        ("n_embd", ctypes.c_int32), ("n_ff", ctypes.c_int32),
        ("fmt", ctypes.c_int32),  # formhp-expfmt-gguf-1030: format word (0 = 36-byte ggml blocks), the old tail padding
    ]


class CopyItem(ctypes.Structure):
    _fields_ = [
        ("dst_gu", ctypes.c_void_p), ("src_gu", ctypes.c_void_p),
        ("dst_down", ctypes.c_void_p), ("src_down", ctypes.c_void_p),
        ("n_embd", ctypes.c_int32), ("n_ff", ctypes.c_int32),
        ("fmt", ctypes.c_int32), ("pad", ctypes.c_int32),  # formhp-expfmt-gguf-1030
    ]


#: bits of a format word: the rows are an external kernel's; the item belongs to a prompt (formhp_nvfp4_avx2.cpp kFmtPrompt: set for a run, no row has it)
FMT_EXT, FMT_PROMPT = 1 << 24, 1 << 26


def fmt_word(e) -> int:
    """formhp-expfmt-gguf-1030: the C ABI format word of a CPU row object (0 = the 36-byte ggml blocks of this library; a row
    object of another format names its own, e.g. GgufCpuRows: bit 24 + gate / up / down ggml types)."""
    return int(getattr(e, "fmt_word", 0) or 0)


def row_view(layer, gu, down, sg=1.0, su=1.0, sd=1.0):
    """formhp-expfmt-more-1030: the boot format's CPU row object over bytes (``ops.cpu_row_view`` of a format with its own rows --
    GGUF, grouped -- else the ggml ExpertGGML). Every place that wraps placed / mapped bytes into a row object goes through here, so
    the rows keep their format word (a bare ExpertGGML would run the 36-byte decode on foreign rows)."""
    from flliper.srt import formhp_expert_format as _ef

    fn = getattr(_ef.current().ops, "cpu_row_view", None)
    return fn(layer, gu, down, sg, su, sd) if fn is not None else ExpertGGML(gu, down, sg, su, sd)


def rebind_rows(e, gu, down):
    """A placed copy of row object ``e`` over new buffers (same format, same scales)."""
    fn = getattr(e, "with_buffers", None)
    return fn(gu, down) if fn is not None else ExpertGGML(gu, down, e.sg, e.su, e.sd)


_EXT_SET: Optional[str] = None


def register_ext_kernel(name: str) -> int:
    """formhp-expfmt-gguf-1030: hand the external row kernel ``name`` (``gguf-ggml``: expfmt/kernel_impl/gguf_cpu.py) to the tier
    library (formhp_set_ext_kernel: function pointers + the arithmetic word) -> KERNEL_EXT. Idempotent per process."""
    global _EXT_SET
    if name == "grouped":   # formhp-expfmt-more-1030: the group formats' ONE parametric kernel on the same external-row contract
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

        d = _ef.current().descriptor
        key = f"grouped:{d.key}:{_ef.current_kind().key}"   # nemochonk-1219 (e1): + the boot's expert kind (the row kernel's activation)
        if _EXT_SET != key:
            gcpu.register_ext(lib(), d)
            _EXT_SET = key
        return KERNEL_EXT
    if name == "exl3-trellis":   # formhp-exl3-1121: the checkpoint's trellis rows, the model's expert geometry from the boot's format entry
        from flliper.srt.expfmt.formats import exl3 as _fx
        from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc

        h, i = _fx.cpu_geometry()
        key = f"exl3:{h}:{i}"
        if _EXT_SET != key:
            xc.register_ext(lib(), h, i)
            _EXT_SET = key
        return KERNEL_EXT
    if name != "gguf-ggml":
        raise FormhpCpuInt4Unavailable(f"{MARK_W4A16} external CPU kernel {name!r} unknown")
    from flliper.srt.expfmt import entry as _entry
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    kind = _entry.current_kind()                                # (gguf-cpu-1229: gate and up bounded where the model says so)
    G = gg.configure(kind)
    arith, prompt = gg.arith_from_env(), gg.prompt_arith()
    key = f"{name}:{arith}:{prompt}:{kind.key}"
    if _EXT_SET != key:
        cast = lambda f: ctypes.cast(f, ctypes.c_void_p)  # noqa: E731
        lib().formhp_set_ext_kernel(cast(G.fgguf_gu_rows), cast(G.fgguf_rows_dot), cast(G.fgguf_row_bytes), int(arith))
        lib().formhp_set_ext_prompt(int(prompt))              # (gguf-cpu16-1229: a prompt's experts have finer activations)
        lib().formhp_set_ext_keep(cast(G.fgguf_keep))         # (.. and a thread rounds an expert's input once, not for every piece of him)
        lib().formhp_set_ext_fall(gg.LAST_ROWS)               # (.. so his pieces are large first and small last, and nobody waits long for the last one)
        _EXT_SET = key
    return KERNEL_EXT


def build_library(force: bool = False) -> str:
    """Compile the extension (once per source hash) and return the .so path. Needs g++ with AVX2 support."""
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("g++ not found; the formhp CPU tier needs a C++20 compiler")
    with open(CSRC, "rb") as f:
        src = f.read()
    for dep in CSRC_DEPS:
        with open(dep, "rb") as f:
            src += f.read()
    tag = hashlib.sha256(src + " ".join(CXXFLAGS).encode()).hexdigest()[:16]
    so = os.path.join(_cache_dir(cxx), f"libformhp_nvfp4_avx2_{tag}.so")
    if not _libs.ready(so, force):
        tmp = so + f".{os.getpid()}.tmp"
        subprocess.run([cxx, *CXXFLAGS, CSRC, "-o", tmp], check=True, capture_output=True, text=True)
        _libs.publish(tmp, so)
    return so


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not cpu_has_avx2():
        raise RuntimeError("CPU lacks avx2/fma/f16c; the Basalt kernel cannot run here")
    L = _libs.load(build_library)
    vp, ci, cf, cs = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
    L.formhp_item_size.restype = ci
    L.formhp_copyitem_size.restype = ci
    assert L.formhp_item_size() == ctypes.sizeof(Item), "Item ABI drift"
    assert L.formhp_copyitem_size() == ctypes.sizeof(CopyItem), "CopyItem ABI drift"
    L.formhp_nvfp4_fits.argtypes = [ci, ci]
    L.formhp_quantize_q8_0.argtypes = [vp, ci, vp]
    L.formhp_ggml_from_native.argtypes = [vp, ctypes.c_int64, ctypes.c_int64, vp, ci, vp]   # formhp-int4gil-1031
    L.formhp_ggml_from_native.restype = ci
    L.formhp_gu_rows.argtypes = [vp, cs, cs, ci, cf, cf, vp, cs, ci, vp, ci, ci, ci]
    L.formhp_down_rows.argtypes = [vp, cs, ci, cf, vp, cs, ci, vp, ci, ci, ci]
    # formhp-cpuw4a16-1029: the W4A16 kernel single-threaded (+ pf, r1_min_nt) and the build's kernel id
    L.formhp_gu_rows_f32.argtypes = [vp, cs, cs, ci, cf, cf, vp, cs, ci, vp, ci, ci, ci, ci, ci]
    L.formhp_down_rows_f32.argtypes = [vp, cs, ci, cf, vp, cs, ci, vp, ci, ci, ci, ci, ci]
    L.formhp_kernel_w4a16_id.restype = ci
    assert L.formhp_kernel_w4a16_id() == KERNEL_W4A16, "kernel id drift"
    # formhp-minachist-1029: the same kernel on ggml-i4 blocks
    L.formhp_gu_rows_f32_i4.argtypes = [vp, cs, cs, ci, cf, cf, vp, cs, ci, vp, ci, ci, ci, ci, ci]
    L.formhp_down_rows_f32_i4.argtypes = [vp, cs, ci, cf, vp, cs, ci, vp, ci, ci, ci, ci, ci]
    L.formhp_kernel_w4a16_i4_id.restype = ci
    assert L.formhp_kernel_w4a16_i4_id() == KERNEL_W4A16_I4, "i4 kernel id drift"
    assert L.formhp_kernel_ext_id() == KERNEL_EXT, "ext kernel id drift"
    # formhp-awqway-1031: the W4A16 driver on q4w16 rows (format word bit 25) + the row bytes of a format word
    L.formhp_gu_rows_f32_q4.argtypes = [ctypes.c_int32, vp, cs, cs, ci, cf, cf, vp, cs, ci, vp, ci, ci, ci, ci]
    L.formhp_gu_rows_f32_q4.restype = ci
    L.formhp_down_rows_f32_q4.argtypes = [ctypes.c_int32, vp, cs, ci, cf, vp, cs, ci, vp, ci, ci, ci, ci]
    L.formhp_down_rows_f32_q4.restype = ci
    L.formhp_fmt_row_bytes.argtypes = [ctypes.c_int32, ci]
    L.formhp_fmt_row_bytes.restype = ctypes.c_longlong
    L.formhp_set_ext_kernel.argtypes = [vp, vp, vp, ci]
    L.formhp_set_ext_prompt.argtypes = [ci]
    L.formhp_set_ext_keep.argtypes = [vp]
    L.formhp_set_ext_fall.argtypes = [ci]
    L.formhp_set_ext_row_align.argtypes = [ci]            # formhp-exl3-1121: the external kernel's output-row block
    L.formhp_steal_cut.argtypes = [vp, ci, ci, ctypes.POINTER(ci), ci]
    L.formhp_steal_cut.restype = ci
    L.formhp_group_set_cuts.argtypes = [vp, ci, ci]       # cpu-input-1228: how an external kernel's experts are cut
    L.formhp_set_ext_along.argtypes = [vp, vp]
    L.formhp_group_along_runs.argtypes = [vp]
    L.formhp_group_along_runs.restype = ctypes.c_uint64
    L.formhp_steal_cut_falling.argtypes = [vp, ci, ci, ci, ctypes.POINTER(ci), ci]
    L.formhp_steal_cut_falling.restype = ci
    L.formhp_group_create.argtypes = [ci, ctypes.POINTER(ci), ctypes.POINTER(ci)]
    L.formhp_group_create.restype = vp
    L.formhp_group_set_capacity.argtypes = [vp, ctypes.POINTER(ctypes.c_double)]
    L.formhp_group_destroy.argtypes = [vp]
    L.formhp_group_set_cpu_home.argtypes = [vp, ctypes.POINTER(ci), ci]   # formhp-cputuer-1027
    L.formhp_group_set_cpu_home.restype = ci
    L.formhp_group_probe_cpus.argtypes = [vp, ci, ctypes.POINTER(ci)]
    L.formhp_group_probe_cpus.restype = ci
    L.formhp_group_run.argtypes = [vp, vp, ci]
    L.formhp_group_run.restype = ci
    L.formhp_group_bench.argtypes = [vp, vp, ci, ci, ci, ctypes.POINTER(ctypes.c_double), ci]
    L.formhp_group_bench.restype = ci
    L.formhp_group_set_knobs.argtypes = [vp, ci, ci, ci, ci, ci]
    L.formhp_group_set_steal.argtypes = [vp, ci, ci]
    L.formhp_group_steal_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64), ci]
    L.formhp_group_steal_stats.restype = ci
    L.formhp_steal_test_gap.argtypes = [ctypes.c_uint64]
    L.formhp_group_set_rt.argtypes = [vp, ci]
    L.formhp_group_rt_selftest.argtypes = [vp, ci, ctypes.POINTER(ci), ci]
    L.formhp_group_rt_selftest.restype = ci
    L.formhp_group_run_beat.argtypes = [vp, vp, ci, vp]
    L.formhp_group_run_beat.restype = ci
    L.formhp_tier_adapter_set_beat.argtypes = [vp, vp]
    L.formhp_group_place.argtypes = [vp, vp, ci]
    L.formhp_group_place.restype = ci
    L.formhp_plan_split.argtypes = [vp, ci, ci, ctypes.POINTER(ctypes.c_double), ci, ctypes.POINTER(ci),
                                    ctypes.POINTER(ci), ci]
    L.formhp_plan_split.restype = ci
    # door adapter (WP15c)
    L.formhp_expertref_size.restype = ci
    assert L.formhp_expertref_size() == ctypes.sizeof(ExpertRef), "ExpertRef ABI drift"
    L.formhp_tier_err_code.argtypes = [ci]
    L.formhp_tier_err_code.restype = ci
    L.formhp_tier_adapter_create.argtypes = [vp, ci, ci]
    L.formhp_tier_adapter_create.restype = vp
    L.formhp_tier_adapter_destroy.argtypes = [vp]
    L.formhp_tier_adapter_register.argtypes = [vp, ci, ci, ctypes.POINTER(ExpertRef)]
    L.formhp_tier_adapter_register.restype = ci
    L.formhp_tier_adapter_registered.argtypes = [vp]
    L.formhp_tier_adapter_registered.restype = ci
    L.formhp_tier_adapter_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64)]
    L.formhp_tier_adapter_nstats.restype = ci
    L.formhp_tier_adapter_cost_hist.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64), ci]
    L.formhp_tier_adapter_cost_hist.restype = ci
    # formhp-cpucold-1026: one door-shaped request straight on a group from a caller-owned ExpertRef table (eager engine)
    L.formhp_tier_run_refs.argtypes = [vp, ctypes.POINTER(ExpertRef), ci, vp, ctypes.POINTER(ctypes.c_uint64)]
    L.formhp_tier_run_refs.restype = ci
    L.formhp_tier_run_prompt.argtypes, L.formhp_tier_run_prompt.restype = L.formhp_tier_run_refs.argtypes, ci      # gguf-cpu16-1229: .. of a prompt
    _LIB = L
    return L


# ---------------------------------------------------------------------------
# Expert container and builders (conversion = the existing bit-exact converters)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ExpertGGML:
    """One expert in the ggml NVFP4 block layout, the CPU tier's resident form.

    ``gu``   uint8 [2*n_ff, n_embd/64, 36]  gate rows then up rows
    ``down`` uint8 [n_embd, n_ff/64, 36]
    ``sg/su/sd`` fp32 per-tensor scales (``weight_scale_2``) of gate, up, down.
    """

    gu: torch.Tensor
    down: torch.Tensor
    sg: float
    su: float
    sd: float

    def __setattr__(self, name: str, value: Any) -> None:
        """formhp-nanscale-1102 (review 61 (1)): ONE choke point by construction -- a global scale (``sg`` / ``su`` / ``sd``) is
        finite or it is never set, whoever the writer is (conversion, boot build, adoption, a future one). Boot 145213:
        a NaN scale went live in a CPU row (layer 47) and stayed for 26 minutes (126 NaN outputs, 61 ``nan != nan`` raises,
        the swap cascade and the async fill switched off, then the 4.7 s stall that killed the peers). Raises
        ``FormhpControlError`` (``.nonfinite = (name, value)``) naming the field; the batch's caller refuses that expert."""
        if name in ("sg", "su", "sd"):
            v = float(value)
            if not math.isfinite(v):
                from flliper.srt.layers.moe.formhp_control import FormhpControlError

                exc = FormhpControlError(f"ExpertGGML.{name} = {v}: a non-finite global scale is refused (a NaN scale in a "
                                         "CPU row is NaN for every token routed to it)")
                exc.nonfinite = (name, v)
                try:  # formhp-r4effect-1102: counted in the FEATURE-EFFECT line (name=r4_roomcopy_nanscale), never a second failure
                    from flliper.srt import formhp_r4_effect as _r4

                    _r4.LEDGER.setter_refused()
                except Exception:  # noqa: BLE001
                    pass
                raise exc
        object.__setattr__(self, name, value)

    @property
    def n_embd(self) -> int:
        return int(self.gu.shape[1]) * GGML_BLOCK_VALUES

    @property
    def n_ff(self) -> int:
        return int(self.gu.shape[0]) // 2

    def nbytes(self) -> int:
        return self.gu.numel() + self.down.numel()


def _gate_up_cpp(gate, up, kind_dtype: Optional[torch.dtype]) -> Optional[torch.Tensor]:
    """formhp-int4gil-1031: the ggml blocks of gate and up written by the C converter into ONE ``[2R, C/64, 36]`` block
    (None = not the C path's call: the caller keeps its torch chain). Equal to ``torch.cat([native_to_ggml(gate), native_to_ggml(up)])``."""
    from flliper.srt.layers.quantization.ggml_blocks_cpp import native_to_ggml_cpp

    gw, uw = gate[0], up[0]
    if tuple(gw.shape) != tuple(uw.shape) or (kind_dtype is not None and up[1].dtype != kind_dtype):
        return None
    rows, cols = int(gw.shape[0]), int(gw.shape[1]) * 2
    if cols % 64:
        return None
    out = torch.empty((2 * rows, cols // 64, 36), dtype=torch.uint8)
    if native_to_ggml_cpp(gw, gate[1], kind_dtype, out=out[:rows]) is None:
        return None
    if native_to_ggml_cpp(uw, up[1], kind_dtype, out=out[rows:]) is None:
        return None
    return out


def expert_from_native_projections(
    gate: Tuple[torch.Tensor, torch.Tensor, float],
    up: Tuple[torch.Tensor, torch.Tensor, float],
    down: Tuple[torch.Tensor, torch.Tensor, float],
) -> ExpertGGML:
    """Each projection is (uint8 [R, C/2] native codes, e4m3 [R, C/16] row-major scales, weight_scale_2)."""
    gu = _gate_up_cpp(gate, up, None)
    if gu is not None:  # formhp-int4gil-1031: gate and up straight into the [2R, ...] block, no torch.cat
        return ExpertGGML(gu, nl.native_to_ggml(down[0], down[1]), float(gate[2]), float(up[2]), float(down[2]))
    g = nl.native_to_ggml(gate[0], gate[1])
    u = nl.native_to_ggml(up[0], up[1])
    d = nl.native_to_ggml(down[0], down[1])
    return ExpertGGML(torch.cat([g, u], 0).contiguous(), d, float(gate[2]), float(up[2]), float(down[2]))


def expert_from_int4_projections(
    gate: Tuple[torch.Tensor, torch.Tensor],
    up: Tuple[torch.Tensor, torch.Tensor],
    down: Tuple[torch.Tensor, torch.Tensor],
) -> ExpertGGML:
    """formhp-minachist-1029: an INT4 g128 expert (each projection = (uint8 [R, C/2] native codes ``q + 8``, fp16 [R, C/128]
    row-major scales), e.g. compressed-tensors ``weight_packed`` through ``int4_expert_layouts.packed_int32_to_native``) -> the
    ggml-i4 ExpertGGML the CPU tier holds (sg = su = sd = 1.0: INT4 g128 has no per-projection factor). Exact (the converter is
    a nibble permutation, fp16 -> fp32 scales)."""
    from flliper.srt.layers.quantization import int4_expert_layouts as il

    gu = _gate_up_cpp(gate[:2], up[:2], gate[1].dtype)
    if gu is not None:  # formhp-int4gil-1031: gate and up straight into the [2R, ...] block, no torch.cat
        return ExpertGGML(gu, il.native_to_ggml_i4(down[0], down[1]), 1.0, 1.0, 1.0)
    g = il.native_to_ggml_i4(gate[0], gate[1])
    u = il.native_to_ggml_i4(up[0], up[1])
    d = il.native_to_ggml_i4(down[0], down[1])
    return ExpertGGML(torch.cat([g, u], 0).contiguous(), d.contiguous(), 1.0, 1.0, 1.0)


def experts_from_native_block(block: nl.NativeExpertBlock) -> List[ExpertGGML]:
    """Native block (w13 [up, gate], swizzled scales) -> ggml experts. Gate and up share ``gs13``."""
    h, i = block.hidden, block.inter
    s13 = nl.unswizzle_blockscale_batched(block.s13, 2 * i, h // nl.GROUP)
    s2 = nl.unswizzle_blockscale_batched(block.s2, h, i // nl.GROUP)
    out = []
    for e in range(block.num_experts):
        w13 = nl.swap_gate_up(block.w13[e : e + 1], 1)[0]  # [gate, up]
        s13g = nl.swap_gate_up(s13[e : e + 1], 1)[0]
        gu = nl.native_to_ggml(w13, s13g)
        out.append(ExpertGGML(gu, nl.native_to_ggml(block.w2[e], s2[e]), float(block.gs13[e]), float(block.gs13[e]),
                              float(block.gs2[e])))
    return out


def experts_from_marlin_block(
    block: nl.MarlinExpertBlock, ids: Optional[Sequence[int]] = None, impl: str = "gather"
) -> List[ExpertGGML]:
    """The variant-(a) path: Marlin-resident experts -> native (bit-exact inverse) -> ggml (cold copy for the CPU tier)."""
    return experts_from_native_block(nl.marlin_to_native(block, ids, impl))


# ---------------------------------------------------------------------------
# Single-thread forward (no pools) and activation quantiser
# ---------------------------------------------------------------------------


def _ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


def quantize_q8_0(x: torch.Tensor) -> torch.Tensor:
    """fp32 [..., n] -> uint8 [..., n/32, 34] (fp16 scale + 32 int8), ggml quantize_row_q8_0 arithmetic."""
    x = x.to(torch.float32).contiguous()
    n = x.shape[-1]
    if n % Q8_BLOCK_VALUES:
        raise ValueError(f"n={n} is not a multiple of 32")
    out = torch.empty((*x.shape[:-1], n // Q8_BLOCK_VALUES, Q8_BLOCK_BYTES), dtype=torch.uint8)
    flat_x, flat_o = x.reshape(-1, n), out.reshape(-1, n // Q8_BLOCK_VALUES * Q8_BLOCK_BYTES)
    L = lib()
    for r in range(flat_x.shape[0]):
        L.formhp_quantize_q8_0(_ptr(flat_x[r]), n, _ptr(flat_o[r]))
    return out


def expert_forward_single(e: ExpertGGML, x: torch.Tensor, kernel: Optional[int] = None, *, pf: int = 0,
                          r1_min_nt: int = 3) -> torch.Tensor:
    """One expert on one thread: x fp32 [nt, n_embd] -> fp32 [nt, n_embd] (= sd * down(silu(sg*gate)*(su*up))).

    ``kernel``: the arithmetic -- None = the process's (:func:`tier_kernel`), ``KERNEL_W4A16`` = fp32 activations,
    ``KERNEL_W4A16_I4`` = the same on ggml-i4 blocks (INT4 g128), any Q8 value = Q8_0 activations (the Basalt kernels; the fast
    Q8 path is bit-identical to them; NVFP4 blocks only). ``pf`` / ``r1_min_nt`` only reach the W4A16 kernels and never change a
    bit of their result."""
    if fmt_is_q4(fmt_word(e)):   # formhp-awqway-1031: q4w16 rows carry their decoder in the word (W4A16 driver)
        return expert_forward_q4(e, x, pf=pf)
    L = lib()
    x = x.to(torch.float32).contiguous()
    nt, n_embd, n_ff = x.shape[0], e.n_embd, e.n_ff
    kern = tier_kernel() if kernel is None else int(kernel)
    if kern in W4A16_KERNELS:
        gu_f, dn_f = ((L.formhp_gu_rows_f32_i4, L.formhp_down_rows_f32_i4) if kern == KERNEL_W4A16_I4
                      else (L.formhp_gu_rows_f32, L.formhp_down_rows_f32))
        gu_row = (n_embd // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES
        ff = torch.empty(nt, n_ff, dtype=torch.float32)
        gu_f(_ptr(e.gu), gu_row, n_ff * gu_row, n_embd, e.sg, e.su, _ptr(x), n_embd, nt, _ptr(ff), n_ff, 0, n_ff, int(pf),
             int(r1_min_nt))
        out = torch.empty(nt, n_embd, dtype=torch.float32)
        dn_f(_ptr(e.down), (n_ff // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES, n_ff, e.sd, _ptr(ff), n_ff, nt, _ptr(out), n_embd, 0,
             n_embd, int(pf), int(r1_min_nt))
        return out
    q8 = quantize_q8_0(x).reshape(nt, -1)
    ff = torch.empty(nt, n_ff, dtype=torch.float32)
    gu_row = (n_embd // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES
    L.formhp_gu_rows(_ptr(e.gu), gu_row, n_ff * gu_row, n_embd, e.sg, e.su, _ptr(q8), q8.shape[1], nt, _ptr(ff), n_ff,
                     0, n_ff)
    qf = quantize_q8_0(ff).reshape(nt, -1)
    out = torch.empty(nt, n_embd, dtype=torch.float32)
    L.formhp_down_rows(_ptr(e.down), (n_ff // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES, n_ff, e.sd, _ptr(qf), qf.shape[1],
                       nt, _ptr(out), n_embd, 0, n_embd)
    return out


def fmt_is_q4(word: int) -> bool:
    """formhp-awqway-1031: a format word of the q4w16 rows (bit 25, not the external-kernel bit 24)."""
    return bool((int(word) >> 25) & 1) and not bool((int(word) >> 24) & 1)


def expert_forward_q4(e, x: torch.Tensor, *, pf: int = 0) -> torch.Tensor:
    """formhp-awqway-1031: one expert of q4w16 rows (``e.fmt_word`` bit 25) on one thread through the W4A16 driver: x fp32 [nt, n_embd]
    -> fp32 [nt, n_embd] = sd * down(silu(sg*gate)*(su*up)). The group formats' 4-bit rows on the NVFP4 way."""
    L = lib()
    word = int(fmt_word(e))
    if not fmt_is_q4(word):
        raise ValueError(f"expert_forward_q4: format word {word:#x} is not a q4w16 word")
    x = x.to(torch.float32).contiguous()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    nt, n_embd, n_ff = int(x.shape[0]), int(e.n_embd), int(e.n_ff)
    gu_row, dn_row = int(L.formhp_fmt_row_bytes(word, n_embd)), int(L.formhp_fmt_row_bytes(word, n_ff))
    if gu_row <= 0 or dn_row <= 0 or int(e.gu.numel()) != 2 * n_ff * gu_row or int(e.down.numel()) != n_embd * dn_row:
        raise ValueError(f"expert_forward_q4: rows gu {tuple(e.gu.shape)} / down {tuple(e.down.shape)} do not match word {word:#x} "
                         f"(row bytes {gu_row} / {dn_row})")
    gu, dn = e.gu.contiguous(), e.down.contiguous()
    ff = torch.empty(nt, n_ff, dtype=torch.float32)
    rc = L.formhp_gu_rows_f32_q4(word, _ptr(gu), gu_row, n_ff * gu_row, n_embd, float(e.sg), float(e.su), _ptr(x), n_embd, nt, _ptr(ff),
                                 n_ff, 0, n_ff, int(pf))
    out = torch.empty(nt, n_embd, dtype=torch.float32)
    rc |= L.formhp_down_rows_f32_q4(word, _ptr(dn), dn_row, n_ff, float(e.sd), _ptr(ff), n_ff, nt, _ptr(out), n_embd, 0, n_embd,
                                    int(pf))
    if rc != 0:
        raise ValueError(f"expert_forward_q4: the library refused format word {word:#x}")
    return out


def expert_forward_oracle_float64(
    x: torch.Tensor,
    gate: Tuple[torch.Tensor, torch.Tensor, float],
    up: Tuple[torch.Tensor, torch.Tensor, float],
    down: Tuple[torch.Tensor, torch.Tensor, float],
) -> torch.Tensor:
    """Float64 oracle from the raw ModelOpt tensors (same dequant as the WP5 oracle): fp32 activations, no quantisation."""
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64

    wg = dequant_modelopt_float64(gate[0], gate[1], torch.tensor(gate[2]))
    wu = dequant_modelopt_float64(up[0], up[1], torch.tensor(up[2]))
    wd = dequant_modelopt_float64(down[0], down[1], torch.tensor(down[2]))
    x64 = x.to(torch.float64)
    g, u = x64 @ wg.T, x64 @ wu.T
    return ((g * torch.sigmoid(g)) * u) @ wd.T


# ---------------------------------------------------------------------------
# formhp-cpuw4a16-1029: the arithmetic of the process (W4A16 by default) and its boot self-test
# ---------------------------------------------------------------------------
_E2M1_DOUBLED = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)


def _ue4m3_half(s: np.ndarray) -> np.ndarray:
    """UE4M3 sub-block scale at HALF value (the kernel's ScaleLut): codes 0 / 0x7F give 0, bit 7 ignored."""
    x = s.astype(np.int64) & 0x7F
    e, m = x >> 3, x & 7
    v = np.where(e == 0, m / 1024.0, np.ldexp(1.0 + m / 8.0, (e - 8).astype(np.int64)))
    return np.where((x == 0) | (x == 0x7F), 0.0, v)


def ggml_dequant_float64(blocks: torch.Tensor) -> np.ndarray:
    """uint8 [rows, n/64, 36] ggml NVFP4 blocks -> float64 [rows, n]: the exact weight values the kernels decode
    (doubled E2M1 code x half-value scale; value j of a 16-value sub-block = byte j low nibble, j+8 high nibble)."""
    b = blocks.numpy() if isinstance(blocks, torch.Tensor) else np.asarray(blocks)
    rows, nb = b.shape[0], b.shape[1]
    sc = _ue4m3_half(b[..., :4])                                    # [rows, nb, 4]
    qs = b[..., 4:].reshape(rows, nb, 4, 8).astype(np.int64)        # [rows, nb, sub, byte]
    codes = np.concatenate([qs & 0x0F, qs >> 4], axis=-1)           # [rows, nb, sub, 16]
    return (_E2M1_DOUBLED[codes] * sc[..., None]).reshape(rows, nb * GGML_BLOCK_VALUES)


def expert_forward_ggml_float64(e: ExpertGGML, x: torch.Tensor) -> np.ndarray:
    """The float64 oracle on the ggml blocks themselves (what the CPU tier holds): exact weights, exact activations."""
    x64 = x.to(torch.float64).numpy()
    n_ff = e.n_ff
    wgu = ggml_dequant_float64(e.gu)
    g, u = (x64 @ wgu[:n_ff].T) * e.sg, (x64 @ wgu[n_ff:].T) * e.su
    return ((g / (1.0 + np.exp(-g))) * u) @ ggml_dequant_float64(e.down).T * e.sd


def ggml_i4_dequant_float64(blocks: torch.Tensor) -> np.ndarray:
    """uint8 [rows, n/64, 36] ggml-i4 blocks -> float64 [rows, n] ((nibble - 8) x the block's fp32 scale): the oracle of
    :mod:`int4_expert_layouts` (``dequant_ggml_i4_float64``), as numpy."""
    from flliper.srt.layers.quantization import int4_expert_layouts as il

    b = blocks if isinstance(blocks, torch.Tensor) else torch.from_numpy(np.asarray(blocks))
    return il.dequant_ggml_i4_float64(b.contiguous()).numpy()


def expert_forward_ggml_i4_float64(e: ExpertGGML, x: torch.Tensor) -> np.ndarray:
    """The float64 oracle of an ExpertGGML in ggml-i4 form: exact weights, exact activations (sg/su/sd applied as held)."""
    x64 = x.to(torch.float64).numpy()
    n_ff = e.n_ff
    wgu = ggml_i4_dequant_float64(e.gu)
    g, u = (x64 @ wgu[:n_ff].T) * e.sg, (x64 @ wgu[n_ff:].T) * e.su
    return ((g / (1.0 + np.exp(-g))) * u) @ ggml_i4_dequant_float64(e.down).T * e.sd


def synthetic_i4_expert(n_embd: int, n_ff: int, g: torch.Generator, *, scale_max: float = 0.02) -> ExpertGGML:
    """A ggml-i4 expert built through the real converter (int4_expert_layouts.native_to_ggml_i4): uniform random codes (all 16
    nibbles, -8 included), fp16 group scales up to ``scale_max`` with an fp16 subnormal, a zero and a large scale planted."""

    def proj(r: int, c: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 256, (r, c // 2), dtype=torch.uint8, generator=g)
        s = (torch.rand(r, c // 128, generator=g) * scale_max + scale_max * 1e-3).to(torch.float16)
        s[0, 0] = 3.0e-6       # fp16 subnormal
        if s.shape[1] > 1:
            s[0, 1] = 0.0      # a dead group
        s[-1, -1] = 0.75       # a large scale
        return w, s

    return expert_from_int4_projections(proj(n_ff, n_embd), proj(n_ff, n_embd), proj(n_embd, n_ff))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


#: W4A16 self-test bound: rel-L2 against the float64 oracle. fp32 accumulation over <= 2560 terms stays ~1e-7; Q8_0
#: activations measure ~1e-2 on the same data (the test prints both) -- the bound separates them by orders of magnitude.
W4A16_SELFTEST_REL_L2_MAX = 1e-5


def w4a16_selftest(seed: int = 29) -> Tuple[bool, str]:
    """The W4A16 kernel on a synthetic expert (n_embd 512, n_ff 256, every UE4M3 code incl. 0 / 0x7F, 5 tokens of bf16-valued
    activations with outlier channels): (1) rel-L2 vs the float64 oracle below ``W4A16_SELFTEST_REL_L2_MAX``; (2) bit-equal across
    the kernel variants (r1_min_nt 1 / 3 / 9, prefetch on / off, token groups 1..5); (3) the Q8_0 kernel on the same data, reported
    (it must be farther from the oracle -- else the W4A16 path did not run). CPU only, a few ms."""
    g = torch.Generator().manual_seed(int(seed))
    n_embd, n_ff, nt = 512, 256, 5
    gu = torch.randint(0, 256, (2 * n_ff, n_embd // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (n_embd, n_ff // 64, 36), dtype=torch.uint8, generator=g)
    for t in (gu, dn):
        t[..., :4] = torch.randint(40, 72, t[..., :4].shape, dtype=torch.uint8, generator=g)
    gu[0, 0, :4] = torch.tensor([0, 0x7F, 0x80, 3], dtype=torch.uint8)   # zero, NaN code, sign bit, subnormal
    e = ExpertGGML(gu.contiguous(), dn.contiguous(), 0.013, 0.021, 0.034)
    x = torch.randn(nt, n_embd, generator=g)
    x[:, 7] *= 40.0   # an outlier channel, the shape Q8_0 blocks lose precision on
    x = x.to(torch.bfloat16).float()
    ref = expert_forward_ggml_float64(e, x)
    out = expert_forward_single(e, x, KERNEL_W4A16, pf=0, r1_min_nt=3)
    rel = _rel_l2(out.double().numpy(), ref)
    bits = out.view(torch.int32)
    for pf, r1 in ((1024, 3), (0, 1), (0, 9), (512, 1)):
        o2 = expert_forward_single(e, x, KERNEL_W4A16, pf=pf, r1_min_nt=r1)
        if not tol_pair(out, o2)[0]:   # formhp-p2b-1107: a tolerance, not bits
            return False, f"kernel variants differ beyond the tolerance (pf={pf} r1_min_nt={r1})"
    for t in range(nt):   # the token groups (1..4 and the split 4+1) agree per token within the tolerance
        o1 = expert_forward_single(e, x[t:t + 1], KERNEL_W4A16)
        if not tol_pair(out[t:t + 1], o1)[0]:
            return False, f"token {t} alone differs from its group beyond the tolerance"
    q8 = _rel_l2(expert_forward_single(e, x, KERNEL_Q8_BASALT).double().numpy(), ref)
    ok = rel < W4A16_SELFTEST_REL_L2_MAX and rel < q8
    return ok, f"rel_l2_vs_fp64={rel:.2e} (bound {W4A16_SELFTEST_REL_L2_MAX:.0e}; q8_0 on the same data {q8:.2e}) variants bit-equal"


def w4a16_i4_selftest(seed: int = 29) -> Tuple[bool, str]:
    """formhp-minachist-1029: the W4A16 kernel on ggml-i4 blocks (synthetic INT4 g128 expert n_embd 512, n_ff 256 through the real
    converter; every nibble, fp16 subnormal / zero / large scales; 5 tokens of bf16-valued activations with an outlier channel):
    (1) rel-L2 vs the float64 oracle below ``W4A16_SELFTEST_REL_L2_MAX``; (2) bit-equal across the kernel variants (prefetch,
    r1_min_nt, token groups 1..5); (3) the NVFP4 W4A16 decode on the same bytes is reported and must be FAR from the oracle (else
    the i4 decode did not run). No Q8_0 comparison: there is no Q8_0 arithmetic for ggml-i4. CPU only, a few ms."""
    g = torch.Generator().manual_seed(int(seed))
    n_embd, n_ff, nt = 512, 256, 5
    e = synthetic_i4_expert(n_embd, n_ff, g)
    x = torch.randn(nt, n_embd, generator=g)
    x[:, 7] *= 40.0
    x = x.to(torch.bfloat16).float()
    ref = expert_forward_ggml_i4_float64(e, x)
    out = expert_forward_single(e, x, KERNEL_W4A16_I4, pf=0, r1_min_nt=3)
    rel = _rel_l2(out.double().numpy(), ref)
    bits = out.view(torch.int32)
    for pf, r1 in ((1024, 3), (0, 1), (0, 9), (512, 1)):
        o2 = expert_forward_single(e, x, KERNEL_W4A16_I4, pf=pf, r1_min_nt=r1)
        if not tol_pair(out, o2)[0]:   # formhp-p2b-1107: a tolerance, not bits
            return False, f"i4 kernel variants differ beyond the tolerance (pf={pf} r1_min_nt={r1})"
    for t in range(nt):
        o1 = expert_forward_single(e, x[t:t + 1], KERNEL_W4A16_I4)
        if not tol_pair(out[t:t + 1], o1)[0]:
            return False, f"i4 token {t} alone differs from its group beyond the tolerance"
    with np.errstate(all="ignore"):
        wrong = _rel_l2(np.nan_to_num(expert_forward_single(e, x, KERNEL_W4A16).double().numpy(), nan=1e30, posinf=1e30,
                                      neginf=-1e30), ref)
    ok = rel < W4A16_SELFTEST_REL_L2_MAX and wrong > 1e-2
    return ok, (f"i4 rel_l2_vs_fp64={rel:.2e} (bound {W4A16_SELFTEST_REL_L2_MAX:.0e}; the NVFP4 decode on the same bytes {wrong:.2e}) "
                f"variants bit-equal")


def _env_get(name: str, default):
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- unit context without the registry
        v = os.environ.get(name)
        if v is None:
            return default
        return type(default)(int(v)) if isinstance(default, (bool, int)) else v


_TIER_KERNEL: Optional[int] = None
_TIER_WHY = ""
#: formhp-zca16-1029 (Q1 SOLL 4): one decision per process, also when two threads ask first at the same time
_TIER_LOCK = threading.Lock()
#: formhp-minachist-1029 / formhp-expfmt-1030: the decision is keyed by the boot's expert format (formhp_expert_format.current()),
#: so a format set after a first call is never served a stale kernel; a refusal under int4g128 is cached by name
_TIER_FMT: Optional[str] = None
_TIER_ERR: Optional[str] = None


def _expert_format_name() -> str:
    from flliper.srt import formhp_expert_format as ef

    return ef.current().name


#: formhp-expfmt-1030: the CPU kernel word of an expert format (ExpertFormat.cpu_kernel_name) -> the W4A16 kernel of this library
CPU_KERNEL_OF_WORD = {"w4a16": KERNEL_W4A16, "w4a16_i4": KERNEL_W4A16_I4, "gguf-ggml": KERNEL_EXT, "grouped": KERNEL_EXT,
                      "exl3-trellis": KERNEL_EXT}   # formhp-exl3-1121: the EXL3 rows' own kernel (expfmt/kernel_impl/exl3_cpu.py)


def _cpu_word(fmt_name: Optional[str] = None) -> str:
    """The boot's (or ``fmt_name``'s) CPU kernel word; a format whose CPU stage has no kernel in this library is refused by name
    (expfmt FormatStageRefused -> FormhpCpuInt4Unavailable: no CPU placement, never a requantisation)."""
    from flliper.srt import formhp_expert_format as ef

    f = ef.entry_named(fmt_name) if fmt_name else ef.current()
    word = str(f.cpu_kernel_name)
    if word not in CPU_KERNEL_OF_WORD:
        raise FormhpCpuInt4Unavailable(f"{MARK_W4A16} expert format {f.name}: CPU kernel {word!r} is not in this library "
                                       f"({sorted(CPU_KERNEL_OF_WORD)}) -- the CPU stage refuses the format")
    return word


class FormhpW4A16Failed(RuntimeError):
    """formhp-zca16-1029 (Q1 MUSS 4): the W4A16 self-test failed -- a broken build (it is deterministic and CPU-only); the process stops
    by name instead of computing int8 activations (no expert path with activations below 16 bit)."""


ARITH_W4A16, ARITH_Q8 = "w4a16", "q8"


def requested_arith() -> Tuple[str, str]:
    """formhp-zca16-1029 (both selectable, default w4a16): the CPU tier's arithmetic
    the ENVIRONMENT asks for -> (``w4a16`` | ``q8``, source). ``FLLIPER_FORMHP_CPU_ARITH`` = w4a16 | q8 (aliases q8_0 / int8 / a8;
    a16); unset/default w4a16 honours the legacy ``FLLIPER_FORMHP_CPU_W4A16=0`` (-> q8). Anything else is refused by name (a typo never
    silently selects int8). Identical in every process (the 3080s' assist captures with it, formhp_zc.env_arith)."""
    raw = os.environ.get("FLLIPER_FORMHP_CPU_ARITH")
    v = (raw if raw is not None else str(_env_get("FLLIPER_FORMHP_CPU_ARITH", ARITH_W4A16))).strip().lower()
    if v in ("q8", "q8_0", "int8", "a8"):
        return ARITH_Q8, f"FLLIPER_FORMHP_CPU_ARITH={v}"
    if v not in ("w4a16", "a16", ""):
        raise ValueError(f"FLLIPER_FORMHP_CPU_ARITH={v!r}: expected w4a16 or q8")
    if raw is not None:  # an explicit word wins over the legacy switch
        return ARITH_W4A16, "FLLIPER_FORMHP_CPU_ARITH=" + v
    q8 = int(_env_get("FLLIPER_FORMHP_CPU_KERNEL", KERNEL_Q8_FAST))
    if not bool(_env_get("FLLIPER_FORMHP_CPU_W4A16", True)) and q8 != KERNEL_W4A16:
        return ARITH_Q8, "FLLIPER_FORMHP_CPU_W4A16=0 (legacy)"
    return ARITH_W4A16, "default"


#: cauto: set
#: while a process only PLANS (formhp_chunk_auto.launch_view: the launch's width choice) -- tier_kernel() then answers :func:`planned_tier_kernel`
_PLAN_ONLY: "contextvars.ContextVar[bool]" = contextvars.ContextVar("formhp_cpu_plan_only", default=False)


@contextlib.contextmanager
def plan_only():
    """A block that only plans: :func:`tier_kernel` answers the kernel its decision would choose, without a self-test, without loading or
    registering the tier library, without caching (the process' first real call self-tests as before). For a process that never runs
    the CPU tier -- the launch planning the prefill width candidates (~26 s self-test saved there); the ranks never enter it."""
    tok = _PLAN_ONLY.set(True)
    try:
        yield
    finally:
        _PLAN_ONLY.reset(tok)


def planned_tier_kernel() -> int:
    """The kernel :func:`_tier_kernel_decide` chooses for the boot's expert format when its self-test passes -- what a plan needs (the
    tier-cost key, formhp_tier_cost) -- WITHOUT the self-test, the tier library or the cache. A decision already taken in this process
    is that answer (a cached refusal raises it). What the decision refuses without any self-test (q8 arithmetic on a group or INT4
    format) is refused the same way here."""
    fmt = _expert_format_name()
    if _TIER_FMT == fmt:
        if _TIER_ERR is not None:
            raise FormhpCpuInt4Unavailable(_TIER_ERR)
        if _TIER_KERNEL is not None:
            return _TIER_KERNEL
    arith, src = requested_arith()
    word = _cpu_word(fmt)
    if word == "grouped":
        if arith == ARITH_Q8:
            raise FormhpCpuInt4Unavailable(f"{MARK_W4A16} expert format {fmt}: q8 arithmetic ({src}): the group formats compute W*A16 only")
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

        return KERNEL_W4A16 if gcpu.q4way_active(_ef.current().descriptor) else KERNEL_EXT
    if CPU_KERNEL_OF_WORD[word] == KERNEL_EXT:
        return KERNEL_EXT
    if CPU_KERNEL_OF_WORD[word] == KERNEL_W4A16_I4:
        if arith == ARITH_Q8:
            raise FormhpCpuInt4Unavailable(f"{MARK_W4A16} expert format int4g128 with q8 arithmetic ({src}): no Q8_0 arithmetic for "
                                           "ggml-i4 blocks")
        return KERNEL_W4A16_I4
    if arith == ARITH_Q8:
        q8 = int(_env_get("FLLIPER_FORMHP_CPU_KERNEL", KERNEL_Q8_FAST))
        return q8 if q8 in (KERNEL_Q8_BASALT, KERNEL_Q8_FAST) else KERNEL_Q8_FAST
    return KERNEL_W4A16


def tier_kernel() -> int:
    """The CPU tier's arithmetic in THIS process (cached, under a lock): ``KERNEL_W4A16`` unless ``FLLIPER_FORMHP_CPU_ARITH=q8`` (:func:`requested_arith`; then
    ``FLLIPER_FORMHP_CPU_KERNEL``, a Q8_0 kernel, A/B only). formhp-zca16-1029 (Q1 MUSS 4): a FAILED W4A16 self-test raises
    :class:`FormhpW4A16Failed` (no int8 fall-back); the 3080s do not call this at all -- their zero-copy assist takes the arithmetic the
    host writes into the shared board (``formhp_zc.publish_zc_arith``, Q1 MUSS 3). Inside :func:`plan_only`: :func:`planned_tier_kernel`."""
    if _PLAN_ONLY.get():
        return planned_tier_kernel()
    fmt = _expert_format_name()
    if _TIER_FMT == fmt:
        if _TIER_ERR is not None:
            raise FormhpCpuInt4Unavailable(_TIER_ERR)
        if _TIER_KERNEL is not None:
            return _TIER_KERNEL
    with _TIER_LOCK:
        if _TIER_FMT == fmt:
            if _TIER_ERR is not None:
                raise FormhpCpuInt4Unavailable(_TIER_ERR)
            if _TIER_KERNEL is not None:
                return _TIER_KERNEL
        return _tier_kernel_decide(fmt)


def _tier_kernel_decide(fmt: str) -> int:
    """formhp-minachist-1029: when the boot's expert format is INT4 g128 the answer is ``KERNEL_W4A16_I4`` after
    :func:`w4a16_i4_selftest` passed; ``FLLIPER_FORMHP_CPU_ARITH=q8`` or a failed i4 self-test raise :class:`FormhpCpuInt4Unavailable`
    -- never a Q8_0 fall-back (the Q8 kernels decode NVFP4 only; int8 activations are below the precision rule)."""
    global _TIER_KERNEL, _TIER_WHY, _TIER_FMT, _TIER_ERR
    _TIER_KERNEL, _TIER_WHY, _TIER_FMT, _TIER_ERR = None, "", fmt, None
    q8 = int(_env_get("FLLIPER_FORMHP_CPU_KERNEL", KERNEL_Q8_FAST))
    arith, src = requested_arith()
    word = _cpu_word(fmt)
    if word == "grouped":   # formhp-expfmt-more-1030: W*A16 only, self-test before the tier may place a row
        try:
            if arith == ARITH_Q8:
                raise ValueError(f"q8 arithmetic ({src}): the group formats compute W*A16 only (int8 activations are below the "
                                 "precision rule)")
            from flliper.srt import formhp_expert_format as _ef
            from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

            d = _ef.current().descriptor
            if gcpu.q4way_active(d):
                # formhp-awqway-1031: the NVFP4 way -- the rows are q4w16, the W4A16 driver decodes them (format word bit 25); the
                # self-test pins it bit for bit to the grouped-blk kernel on the same record
                ok, why = gcpu.q4_selftest(d)
                if not ok:
                    raise ValueError(f"q4 selftest=FAILED({why})")
                _TIER_KERNEL, _TIER_WHY = KERNEL_W4A16, f"grouped q4w16 selftest=PASSED {why}"
                logger.info("%s expert format %s: the CPU tier runs the W4A16 driver on q4w16 rows (kernel %d, format word %#x; the "
                            "NVFP4 way, FLLIPER_FORMHP_GROUPED_NVFP4WAY=1) -- %s", MARK_W4A16, fmt, KERNEL_W4A16,
                            gcpu.q4_fmt_word(d), why)
                return _TIER_KERNEL
            ok, why = gcpu.selftest(d)
            if not ok:
                raise ValueError(f"selftest=FAILED({why})")
            _TIER_KERNEL = register_ext_kernel(word)
        except Exception as exc:  # noqa: BLE001 -- named, the boot refuses the CPU stage
            _TIER_ERR = f"{MARK_W4A16} expert format {fmt}: grouped CPU kernel refused: {type(exc).__name__}: {exc}"
            _TIER_WHY = "refused (grouped)"
            logger.error("%s", _TIER_ERR)
            raise FormhpCpuInt4Unavailable(_TIER_ERR) from exc
        _TIER_WHY = f"grouped selftest=PASSED {why}"
        logger.info("%s expert format %s: the CPU tier runs the grouped kernel (kernel %d, external rows; W*A16 dequantised on the "
                    "fly from the checkpoint's codes) -- %s", MARK_W4A16, fmt, KERNEL_EXT, why)
        return _TIER_KERNEL
    if word == "exl3-trellis":   # formhp-exl3-1121: self-test (reference codec, token groups) before the tier may place a row
        try:
            from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc

            ok, why = xc.selftest()
            if not ok:
                raise ValueError(f"selftest=FAILED({why})")
            _TIER_KERNEL = register_ext_kernel(word)
        except Exception as exc:  # noqa: BLE001 -- named, the boot refuses the CPU stage
            _TIER_ERR = f"{MARK_W4A16} expert format {fmt}: EXL3 CPU kernel refused: {type(exc).__name__}: {exc}"
            _TIER_WHY = "refused (exl3)"
            logger.error("%s", _TIER_ERR)
            raise FormhpCpuInt4Unavailable(_TIER_ERR) from exc
        _TIER_WHY = f"exl3 selftest=PASSED {why}"
        logger.info("%s expert format %s: the CPU tier runs the EXL3 row kernel (kernel %d, external rows; the checkpoint's trellis "
                    "decoded on the fly; registered: %s) -- %s", MARK_W4A16, fmt, KERNEL_EXT, xc.active_kernel() or "-", why)
        return _TIER_KERNEL
    if CPU_KERNEL_OF_WORD[word] == KERNEL_EXT:  # formhp-expfmt-gguf-1030: the format brings its own row kernel (GGUF: ggml vec_dot)
        try:
            _TIER_KERNEL = register_ext_kernel(word)
        except Exception as exc:  # noqa: BLE001 -- named, the boot refuses the CPU stage
            _TIER_ERR = f"{MARK_W4A16} expert format {fmt}: external CPU kernel {word} not loadable: {type(exc).__name__}: {exc}"
            _TIER_WHY = "refused (external kernel)"
            logger.error("%s", _TIER_ERR)
            raise FormhpCpuInt4Unavailable(_TIER_ERR) from exc
        from flliper.srt.expfmt.formats import gguf as fg
        from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

        types = {t for three in (fg.boot_types() or {0: (16, 19)}).values() for t in three}
        said = gg.rows_said(types) + ("" if gg.prompt_arith() == gg.arith_from_env() else f"; in a prompt: {gg.rows_said(types, gg.prompt_arith())}")
        _TIER_WHY = f"external kernel {word} ({os.environ.get('FLLIPER_FORMHP_GGUF_ARITH', 'llama')}; {said})"
        logger.info("%s expert format %s: the CPU tier runs the external kernel %s (kernel %d) on the checkpoint's own blocks -- %s (FLLIPER_FORMHP_GGUF_CPU_ROUND=256 = ggml's rounding, FLLIPER_FORMHP_GGUF_ARITH=a16 = measurement)",
                    MARK_W4A16, fmt, word, KERNEL_EXT, said)
        return _TIER_KERNEL
    if CPU_KERNEL_OF_WORD[word] == KERNEL_W4A16_I4:  # formhp-expfmt-1030: the format's CPU kernel word, not its name
        if arith == ARITH_Q8:
            _TIER_ERR = (f"{MARK_W4A16} expert format int4g128 with q8 arithmetic ({src}): there is no Q8_0 arithmetic for "
                         "ggml-i4 blocks (the Q8 kernels decode NVFP4 only) and int8 activations are below the precision rule -- "
                         "refused; W4A16 is the only CPU arithmetic for INT4 g128")
            _TIER_WHY = f"refused (int4g128 + {src})"
            logger.error("%s", _TIER_ERR)
            raise FormhpCpuInt4Unavailable(_TIER_ERR)
        try:
            ok, why = w4a16_i4_selftest()
        except Exception as exc:  # noqa: BLE001 -- named below, the boot refuses
            ok, why = False, f"{type(exc).__name__}: {exc}"
        if not ok:
            _TIER_ERR = (f"{MARK_W4A16} expert format int4g128: i4 selftest=FAILED({why}) -- the CPU tier cannot compute the INT4 "
                         "g128 experts W4A16 and there is no fall-back (Q8_0 decodes NVFP4 only; int8 activations are below the "
                         "precision rule): refused")
            _TIER_WHY = f"i4 selftest=FAILED({why})"
            logger.error("%s", _TIER_ERR)
            raise FormhpCpuInt4Unavailable(_TIER_ERR)
        _TIER_KERNEL, _TIER_WHY = KERNEL_W4A16_I4, f"i4 selftest=PASSED {why}"
        logger.info("%s i4 selftest=PASSED %s -> ON (expert format int4g128): the CPU tier (door, standby, prefill CPU share, "
                    "cold-wave fall-back) and the zero-copy assist compute W4A16 on ggml-i4 blocks (kernel %d, fp32 activations)",
                    MARK_W4A16, why, KERNEL_W4A16_I4)
        return _TIER_KERNEL
    if arith == ARITH_Q8:
        _TIER_KERNEL = q8 if q8 in (KERNEL_Q8_BASALT, KERNEL_Q8_FAST) else KERNEL_Q8_FAST
        _TIER_WHY = f"q8 by choice ({src})"
        logger.warning("%s q8 BY EXPLICIT CHOICE (%s, the W4A16-vs-Q8 measurement of 29.10.): the CPU tier, the door and the "
                       "zero-copy assist compute Q8_0 activations (kernel %d); the prefill CPU share stays off", MARK_W4A16, src,
                       _TIER_KERNEL)
        return _TIER_KERNEL
    try:
        ok, why = w4a16_selftest()
    except Exception as exc:  # noqa: BLE001 -- named below (MUSS 4: stop, never int8)
        ok, why = False, f"{type(exc).__name__}: {exc}"
    if ok:
        _TIER_KERNEL, _TIER_WHY = KERNEL_W4A16, f"selftest=PASSED {why}"
        logger.info("%s selftest=PASSED %s -> ON: the CPU tier (door, standby, prefill CPU share, cold-wave fall-back) and the "
                    "zero-copy assist compute W4A16 (fp32 activations, no int8); FLLIPER_FORMHP_CPU_ARITH=q8 = Q8_0 (A/B measurement)",
                    MARK_W4A16, why)
    else:
        _TIER_WHY = f"selftest=FAILED({why})"
        logger.error("%s selftest=FAILED(%s) -> STOP: the CPU tier would compute int8 activations (W4A16 "
                     "everywhere, no int8 fall-back); a deterministic CPU self-test failing = a broken build -- fix it, or "
                     "FLLIPER_FORMHP_CPU_ARITH=q8 for an explicit Q8_0 measurement", MARK_W4A16, why)
        raise FormhpW4A16Failed(f"{MARK_W4A16} selftest=FAILED: {why}")
    return _TIER_KERNEL


def tier_is_w4a16() -> bool:
    """Whether this process's CPU tier computes W4A16 -- kernel 2 (NVFP4) or 3 (ggml-i4); the prefill CPU share, PFHYB and the
    zero-copy ``a16`` key on it. Under INT4 a refused tier raises :class:`FormhpCpuInt4Unavailable` (never a quiet False)."""
    return tier_kernel() in W4A16_KERNELS


def tier_can_prefill() -> bool:
    """formhp-expfmt-gguf-1030: whether this process's CPU tier may take prefill work (prefill CPU split, PFHYB): a W4A16 tier, or
    a format's own row kernel (KERNEL_EXT: GGUF rows with llama.cpp's number handling -- what the checkpoint is run with
    everywhere; grouped rows: the group formats' W*A16 kernel, formhp-expfmt-more-1030 -- any token count, token groups
    of 4 in the fixed order); a Q8_0 measurement tier never.

    formhp-exl3-1121 (FINDING boot X3A9, 21.11.): NOT the EXL3 row kernel as it stands. It is the correct kernel of the
    stage (door, standby, cold-wave fall-back), but it decodes its tiles scalar, and the prefill split priced it at 23.5 us per row
    (FORMHP-PREFILL-CPUSPLIT, the tier-cost fit of the boot), which it does not reach: the host's loop iterations stood open for more
    than 2 s with ``formhp_prefill_cpu_split.run`` innermost (three samples in 30 s). That was NOT what killed the boot -- the death was
    the cold stream's fall-back (``Exl3ArenaBlock.nbytes``, fixed) --, but it is a share the stage cannot carry. The cold experts of a
    prefill were streamed to the card instead. With ExLlamaV3's own CPU kernels behind the stage (kernel_impl/exl3_cpu fast kernel:
    0.3-0.5 ms a lookup on one thread) the DECODE's cold lookups are affordable; the prefill share stays off until the tier-cost
    fit prices that kernel (a prefill window's cold experts run to thousands of lookups a layer: streaming 133 us an expert wins)."""
    kern = tier_kernel()
    if kern == KERNEL_EXT and _cpu_word() == "exl3-trellis":
        # nemochonk-422b-1223: the int16 kernel (x3) CAN: 292 us an expert and row on 8 threads (bank 23.12.), 210 us by the tier-cost fit, against 0.35-0.4 ms an
        # 8.3 MB expert takes over the uplink (nacht11: 8 672 experts in 3.5 s, the CPU idle). The split prices it by this boot's own measurements.
        # FLLIPER_FORMHP_EXL3_CPU_PREFILL=0 = off
        if str(os.environ.get("FLLIPER_FORMHP_EXL3_CPU_PREFILL", "1")).strip().lower() in ("0", "false", "off", "no"):
            return False
        from flliper.srt.expfmt.kernel_impl import exl3_cpu as _xc

        return _xc.active_kernel() == "x3"
    return kern in W4A16_KERNELS + (KERNEL_EXT,)


def tier_kernel_why() -> str:
    try:
        tier_kernel()
    except FormhpCpuInt4Unavailable:
        pass
    return _TIER_WHY


def kernel_for_format(fmt_name: Optional[str] = None) -> int:
    """The W4A16 kernel that reads the CPU blocks of an expert format (no self-test, no env): ``KERNEL_W4A16_I4`` for int4g128,
    ``KERNEL_W4A16`` for nvfp4 -- for callers that must match a block layout, e.g. a knob check. formhp-awqway-1031: a group format on
    the NVFP4 way (q4w16 rows) reads with the W4A16 driver (``KERNEL_W4A16``; the rows' format word picks the decoder)."""
    word = _cpu_word(fmt_name)
    if word == "grouped":
        from flliper.srt import formhp_expert_format as ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

        f = ef.entry_named(fmt_name) if fmt_name else ef.current()
        if gcpu.q4way_active(f.descriptor):
            return KERNEL_W4A16
    return CPU_KERNEL_OF_WORD[word]


def _reset_tier_kernel_for_tests() -> None:
    global _TIER_KERNEL, _TIER_WHY, _TIER_FMT, _TIER_ERR
    _TIER_KERNEL, _TIER_WHY, _TIER_FMT, _TIER_ERR = None, "", None, None
