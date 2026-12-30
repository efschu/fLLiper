# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121: the CPU-tier kernel of the expert format ``exl3`` (expfmt/csrc/formhp_exl3_cpu.cpp).

The CPU tier, its door, the cold-wave fall-back and the stores carry an EXL3 expert as its two byte runs (kernel_impl/exl3_rows.py: the
checkpoint's rows, nothing converted) and run them through the tier engine's ONE external-row mechanism (formhp_nvfp4_avx2.cpp
KERNEL_EXT): this module builds the row kernel, hands its three functions to the engine and names the rows' format word.

    type byte   bits 0..2 = K - 1, bits 3..4 = codebook (3inst 0, mcg 1, mul1 2), bit 5 = the down projection
    format word bit 24 | gate | up << 8 | down << 16      (the engine's ``fmt_ext`` rows)

TWO kernels serve the contract, function for function:

  * the SCALAR one (csrc/formhp_exl3_cpu.cpp): ExLlamaV3's reconstruction with fp32 activations -- the decode is bit-equal to the
    reference codec (expfmt/exl3_codec.py), 1e-6 from the float64 oracle, every codebook; 6-20 ms a lookup at the real geometry;
  * the FAST one (csrc/formhp_exl3_cpu_fast.cpp over an unmodified copy of ExLlamaV3's own CPU MoE kernels,
    csrc/third_party/exllamav3, MIT): int8 activations exactly as ExLlamaV3 computes an expert on the CPU, 0.3-0.5 ms a lookup on
    one thread of the rig's host (AVX2), ~1.5 % from the oracle; codebook mul1 and integer rates only.

  * formhp-422b-1222, the X3 one (csrc/formhp_exl3_cpu_x3.cpp over an unmodified copy of tqLLM's AVX2 kernels, csrc/third_party/tqllm,
    Apache-2.0): INT16 activations (one scale per 16 values, exact int32 sums), ~3e-4 from the oracle, the checkpoint's own tile order.
    It serves the ONE-MATRIX expert kind (NemoChonk: up / clamped relu^2 / down) -- the two above compute gated experts only -- at K 2..6,
    fast at K 2..3; the rule is 16-bit activations (21.12.). It builds in seconds.

The fast kernel is the stage's kernel whenever it can be (``FLLIPER_EXL3_CPU_FAST``, default on; codebook mul1; a host with AVX2;
the library BUILT). FINDING boot X3A15 (21.11.): after a long prefill the decode ran its cold lookups on the scalar kernel for one
to two and a half minutes at 3-4 tok/s.

Builds: the scalar kernel compiles on first use (g++ -O3 -ffp-contract=off under ``nice -n 19``, seconds, cached per source hash).
The fast kernel takes about three minutes of template code and links the process's torch libraries, so a SERVER PROCESS NEVER
BUILDS IT: ``python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast`` does (the boot chain runs it before the server starts;
cached per source hash and torch version in ``FLLIPER_FORMHP_CPU_LIB_DIR``). Not built = one named line, the scalar kernel serves.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Optional, Tuple

import numpy as np
import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.descriptor import FormatStageRefused

__all__ = ["CSRC", "WORD", "build_library", "lib", "type_byte", "fmt_word", "configure", "register_ext", "run_bytes", "expert_forward",
           "decode_inner", "synthetic_rows", "selftest", "FAST_CSRC", "ENV_FAST", "fast_on", "fast_library_path", "build_fast_library",
           "fast_lib", "fast_why", "use_fast", "active_kernel", "ARITH_FP32", "ARITH_INT8"]

_CSRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")
CSRC = os.path.join(_CSRC_DIR, "formhp_exl3_cpu.cpp")
#: the fast kernel: the shim and the vendored ExLlamaV3 files it includes (all three are the library's source hash)
FAST_CSRC = os.path.join(_CSRC_DIR, "formhp_exl3_cpu_fast.cpp")
FAST_DEPS = (os.path.join(_CSRC_DIR, "third_party", "exllamav3", "cpu", "moe_mul1.cpp"),
             os.path.join(_CSRC_DIR, "third_party", "exllamav3", "cpu", "moe_mul1.h"))
#: ``FLLIPER_EXL3_CPU_FAST`` (default ON; 0 = the scalar kernel serves the stage -- a measurement arm)
ENV_FAST = "FLLIPER_EXL3_CPU_FAST"
#: the engine's arithmetic word of the registered kernel (formhp_set_ext_kernel): fp32 activations / int8 activations as ExLlamaV3
ARITH_FP32, ARITH_INT8 = 0, 1
#: formhp-422b-1222: the engine's word for the X3 kernel (int16 activations: reported as the fp32 class -- no 8-bit rounding anywhere)
X3_CSRC = os.path.join(_CSRC_DIR, "formhp_exl3_cpu_x3.cpp")
X3_DEPS = tuple(os.path.join(_CSRC_DIR, "third_party", "tqllm", f) for f in ("cpu_x3.cpp", "cpu_x3.hpp", "x3_record.hpp"))
X3_BOUND = 2e-3
#: cpu-input-1228: how far two runs of this kernel may lie apart, |a - b| / |b| of a row: threads that share an expert along his input add their sums in the order they come (32-bit floats). Measured 0.6
#: to 1.3e-5 with experts of DeepSeek-V4.1's and the 422B's size, against 3.3 to 4.1e-4 that the int16 activations cost against the float64 result; a stretch of the input left out or in the wrong place: 0.7 and more
X3_SPREAD = 1e-4
#: the type byte of a one-matrix expert's absent gate (its row bytes are 0: formhp_nvfp4_avx2.cpp ext_gate_absent)
GATE_ABSENT = 0x80
#: the self-test's bound against the float64 oracle: the scalar kernel computes in fp32, the fast one quantises every activation row to
#: int8 (ExLlamaV3's CPU arithmetic: measured 1.2e-2 .. 1.5e-2 on random rows)
SCALAR_BOUND, FAST_BOUND = 1e-4, 5e-2
#: rows of one output block of a projection (the 128-wide Hadamard rotation): the row granularity both kernels compute in
ROW_BLOCK = 128
#: the CPU kernel word of the format entry (ExpertFormat.cpu_kernel_name)
WORD = "exl3-trellis"
FMT_EXT_BIT = 1 << 24


def build_library(force: bool = False) -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise FormatStageRefused("cpu: g++ not found -- the EXL3 CPU kernel cannot be built")
    with open(CSRC, "rb") as fh:
        tag = hashlib.sha256(fh.read()).hexdigest()[:16]
    d = os.environ.get("FLLIPER_FORMHP_CPU_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_cpu_lib")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"formhp_exl3_cpu_{tag}.so")
    if os.path.exists(so) and not force:
        return so
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-ffp-contract=off"]
    tmp = so + f".tmp{os.getpid()}"
    nice = [shutil.which("nice"), "-n", "19"] if shutil.which("nice") else []
    r = subprocess.run([*nice, cxx, *flags, CSRC, "-o", tmp], capture_output=True, text=True)
    if r.returncode:
        raise FormatStageRefused(f"cpu: the EXL3 CPU kernel does not build ({r.returncode}): {r.stderr[-1500:]}")
    os.replace(tmp, so)
    return so


def x3_library_path() -> str:
    h = hashlib.sha256()
    for f in (X3_CSRC,) + X3_DEPS:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return os.path.join(_lib_dir(), f"formhp_exl3_cpu_x3_{h.hexdigest()[:16]}.so")


def build_x3_library(force: bool = False) -> str:
    """Compile the X3 kernel (seconds, ``nice -n 19``; cached per source hash)."""
    so = x3_library_path()
    if os.path.exists(so) and not force:
        return so
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise FormatStageRefused("cpu: g++ not found -- the EXL3 X3 kernel cannot be built")
    tmp = so + f".tmp{os.getpid()}"
    nice = [shutil.which("nice"), "-n", "19"] if shutil.which("nice") else []
    r = subprocess.run([*nice, cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-I", _CSRC_DIR, X3_CSRC, "-o", tmp], capture_output=True, text=True)
    if r.returncode:
        raise FormatStageRefused(f"cpu: the EXL3 X3 kernel does not build ({r.returncode}): {r.stderr[-1500:]}")
    os.replace(tmp, so)
    return so


_X3: Optional[ctypes.CDLL] = None


def x3_lib() -> ctypes.CDLL:
    """The X3 kernel's library (built on first use). It is the ONLY kernel of a one-matrix expert: every failure raises, named."""
    global _X3
    with _LOCK:
        if _X3 is None:
            L = ctypes.CDLL(build_x3_library())
            if L.fexl3x_abi() != 1:
                raise FormatStageRefused("cpu: EXL3 X3 kernel ABI drift")
            vp, ci, ll, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_size_t
            L.fexl3x_configure.argtypes = [ci, ci, ci, ctypes.c_float]
            L.fexl3x_row_bytes.argtypes, L.fexl3x_row_bytes.restype = [ci, ll], ll
            L.fexl3x_expert_forward.argtypes = [ci, ci, vp, ci, vp, vp, ci, vp]
            L.fexl3x_gu_rows.argtypes = [ci, vp, sz, ci, vp, sz, ci, vp, ci, vp, ci, ci, ci]
            L.fexl3x_rows_dot.argtypes = [ci, vp, sz, ci, vp, ci, vp, ci, ci, ctypes.c_float, ci]
            _X3 = L
        return _X3


def _kind(kind=None):
    if kind is not None:
        return kind
    from flliper.srt.expfmt.entry import current_kind

    return current_kind()


def _boot_rates() -> Tuple[Any, ...]:
    from flliper.srt.expfmt.formats import exl3 as _fx

    return tuple(k for kk in _fx.boot_bits().values() for k in kk)


def needs_x3(kind=None, rates: Optional[Tuple[Any, ...]] = None) -> bool:
    """True = only the X3 kernel computes these experts: one matrix, an activation limit, or a half-step rate among ``rates`` (None = the
    boot's layers). The scalar and the int8 kernel know neither a limit nor a half step."""
    k = _kind(kind)
    if not k.gated or float(k.clamp) > 0.0:
        return True
    return any(r in codec.HALF_RATES for r in (_boot_rates() if rates is None else rates))


def configure_x3(hidden: int, inter: int, kind=None) -> ctypes.CDLL:
    k = _kind(kind)
    L = x3_lib()
    rc = int(L.fexl3x_configure(int(hidden), int(inter), 0 if k.gated else 1, float(k.clamp)))
    if rc != 0:
        raise FormatStageRefused(f"cpu: the EXL3 X3 kernel refuses {hidden} -> {inter} of kind {k.key} ({rc}): widths in multiples of 128, a clamp > 0")
    return L


def fast_on() -> bool:
    return str(os.environ.get(ENV_FAST, "1")).strip().lower() not in ("0", "false", "off", "no")


def _lib_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_CPU_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_cpu_lib")
    os.makedirs(d, exist_ok=True)
    return d


def fast_library_path() -> str:
    """Where this process's fast kernel library lies when built: one file per source (shim + the two vendored files) and torch
    version (the library links the torch it was built against)."""
    h = hashlib.sha256()
    for f in (FAST_CSRC,) + FAST_DEPS:
        with open(f, "rb") as fh:
            h.update(fh.read())
    h.update(str(torch.__version__).encode())
    return os.path.join(_lib_dir(), f"formhp_exl3_cpu_fast_{h.hexdigest()[:16]}.so")


def build_fast_library(force: bool = False, log=None) -> str:
    """Compile the fast kernel (about three minutes; ``nice -n 19``). Never called by a server process -- the boot chain, a test
    session or a person runs it (``python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast``)."""
    import sysconfig

    so = fast_library_path()
    if os.path.exists(so) and not force:
        return so
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise FormatStageRefused("cpu: g++ not found -- the fast EXL3 CPU kernel cannot be built")
    troot = os.path.dirname(torch.__file__)
    tinc, tlib = os.path.join(troot, "include"), os.path.join(troot, "lib")
    pinc = sysconfig.get_paths().get("include") or ""
    for need, what in ((os.path.join(tinc, "ATen", "Tensor.h"), "the torch headers"), (os.path.join(pinc, "Python.h"), "Python.h"),
                       (os.path.join(tlib, "libtorch_cpu.so"), "libtorch_cpu.so")):
        if not os.path.exists(need):
            raise FormatStageRefused(f"cpu: the fast EXL3 CPU kernel needs {what} ({need} is missing)")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-w", "-I", _CSRC_DIR, "-I", tinc,
             "-I", os.path.join(tinc, "torch", "csrc", "api", "include"), "-I", pinc]
    link = ["-L", tlib, "-ltorch_cpu", "-lc10", f"-Wl,-rpath,{tlib}"]
    tmp = so + f".tmp{os.getpid()}"
    nice = [shutil.which("nice"), "-n", "19"] if shutil.which("nice") else []
    if log is not None:
        log(f"[exl3-cpu] building the fast kernel -> {so} (about three minutes)")
    r = subprocess.run([*nice, cxx, *flags, FAST_CSRC, "-o", tmp, *link], capture_output=True, text=True)
    if r.returncode:
        raise FormatStageRefused(f"cpu: the fast EXL3 CPU kernel does not build ({r.returncode}): {r.stderr[-1500:]}")
    os.replace(tmp, so)
    return so


_LIB: Optional[ctypes.CDLL] = None
_LOCK = threading.Lock()
_GEO: Optional[Tuple[int, int]] = None
_FAST: Any = None            # None = not looked at yet, False = not available (``_FAST_WHY`` says why), else the library
_FAST_WHY = ""
_ACTIVE = ""                 # the kernel handed to the tier engine by the last register_ext: "fast" / "scalar"
ISA_NAMES = ("scalar", "avx2", "avx512bw", "avx512vnni", "avx512vbmi")


def fast_lib() -> Optional[ctypes.CDLL]:
    """The fast kernel's library, or None with :func:`fast_why` (switched off, not built, a host without AVX2, a load error).
    Loads a BUILT library only."""
    global _FAST, _FAST_WHY
    with _LOCK:
        if _FAST is not None:
            return _FAST or None
        if not fast_on():
            _FAST, _FAST_WHY = False, f"switched off ({ENV_FAST}=0)"
            return None
        try:
            so = fast_library_path()
            if not os.path.exists(so):
                _FAST, _FAST_WHY = False, (f"not built ({os.path.basename(so)} is not in {os.path.dirname(so)}: "
                                           "python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast)")
                return None
            L = ctypes.CDLL(so)
            if L.fexl3f_abi() != 1:
                raise OSError("ABI drift")
            isa = int(L.fexl3f_isa())
            if isa < 1:
                _FAST, _FAST_WHY = False, "this host has no AVX2 (ExLlamaV3's scalar tier is no gain over the scalar kernel)"
                return None
            vp, ci, ll, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_size_t
            L.fexl3f_configure.argtypes = [ci, ci]
            L.fexl3f_row_bytes.argtypes = [ci, ll]
            L.fexl3f_row_bytes.restype = ll
            L.fexl3f_expert_forward.argtypes = [ci, vp, ci, vp, vp, ci, vp]
            L.fexl3f_gu_rows.argtypes = [ci, vp, sz, ci, vp, sz, ci, vp, ci, vp, ci, ci, ci]
            L.fexl3f_rows_dot.argtypes = [ci, vp, sz, ci, vp, ci, vp, ci, ci, ctypes.c_float, ci]
            _FAST, _FAST_WHY = L, f"ExLlamaV3 CPU kernels, {ISA_NAMES[isa] if isa < len(ISA_NAMES) else isa}, int8 activations"
            if _GEO is not None:
                L.fexl3f_configure(*_GEO)
            return L
        except Exception as exc:  # noqa: BLE001 -- named; the scalar kernel serves
            _FAST, _FAST_WHY = False, f"not loadable ({type(exc).__name__}: {str(exc)[:200]})"
            return None


def fast_why() -> str:
    fast_lib()
    return _FAST_WHY


def _reset_fast_for_tests() -> None:
    """Forget the fast kernel's decision and the registered kernel (a test that changes the switch / the library path)."""
    global _FAST, _FAST_WHY, _ACTIVE
    with _LOCK:
        _FAST, _FAST_WHY, _ACTIVE = None, "", ""


def _boot_codebook() -> str:
    try:
        from flliper.srt.expfmt.formats import exl3 as _fx

        return str(_fx.boot_codebook())
    except Exception:  # noqa: BLE001 -- no boot checkpoint (a test, the builder): the common codebook
        return "mul1"


def use_fast(codebook: Optional[str] = None) -> bool:
    """True = the fast kernel serves rows of ``codebook`` (None = the boot's): it reads mul1 only."""
    return (codebook or _boot_codebook()) == "mul1" and fast_lib() is not None


def active_kernel() -> str:
    """"fast" / "scalar" = what the last :func:`register_ext` handed the tier engine ("" before any)."""
    return _ACTIVE


def lib() -> ctypes.CDLL:
    global _LIB
    with _LOCK:
        if _LIB is None:
            L = ctypes.CDLL(build_library())
            assert L.fexl3_abi() == 1, "EXL3 CPU kernel ABI drift"
            vp, ci, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
            L.fexl3_configure.argtypes = [ci, ci]
            L.fexl3_row_bytes.argtypes = [ci, ll]
            L.fexl3_row_bytes.restype = ll
            L.fexl3_expert_forward.argtypes = [ci, vp, ci, vp, vp, ci, vp]
            L.fexl3_decode_inner.argtypes = [ci, vp, ci, ci, vp]
            _LIB = L
        return _LIB


def type_byte(k: int, codebook: str, down: bool) -> int:
    try:
        k = codec.as_rate(k)
    except codec.Exl3CodecError as exc:
        raise FormatStageRefused(f"cpu: {exc}") from exc
    if codebook not in codec.CODEBOOKS:
        raise FormatStageRefused(f"cpu: EXL3 codebook {codebook!r} not in {tuple(codec.CODEBOOKS)}")
    return (int(k) - 1) | (codec.CODEBOOKS[codebook] << 3) | (32 if down else 0) | (64 if k in codec.HALF_RATES else 0)


def fmt_word(k13: int, k2: int, codebook: str, shards: int = 2) -> int:
    """The tier engine's format word of an EXL3 expert's rows (formhp_nvfp4_avx2.cpp fmt_ext); a one-matrix expert has no gate rows."""
    t = type_byte(k13, codebook, False)
    if int(shards) == 1:
        return FMT_EXT_BIT | GATE_ABSENT | (t << 8) | (type_byte(k2, codebook, True) << 16)
    return FMT_EXT_BIT | t | (t << 8) | (type_byte(k2, codebook, True) << 16)


def configure(hidden: int, inter: int) -> None:
    """The model's expert geometry, once per process (the engine's contract hands a kernel the input width only)."""
    global _GEO
    if lib().fexl3_configure(int(hidden), int(inter)) != 0:
        raise FormatStageRefused(f"cpu: EXL3 experts {hidden} -> {inter}: both widths must be multiples of 128")
    _GEO = (int(hidden), int(inter))
    if _FAST:                                             # a loaded fast kernel follows the same geometry
        _FAST.fexl3f_configure(int(hidden), int(inter))


def run_bytes(hidden: int, inter: int, k13: int, k2: int, kind=None) -> Tuple[int, int]:
    """(bytes of ``gu``, bytes of ``down``) as the ENGINE sizes them -- rows x row_bytes; = exl3_rows.row_bytes (a test pins it)."""
    if needs_x3(kind, (k13, k2)):
        X = configure_x3(hidden, inter, kind)
        rg, rd = int(X.fexl3x_row_bytes(type_byte(k13, "mul1", False), int(hidden))), int(X.fexl3x_row_bytes(type_byte(k2, "mul1", True), int(inter)))
        if rg <= 0 or rd <= 0:
            raise FormatStageRefused(f"cpu: the EXL3 X3 kernel refuses the geometry {hidden} -> {inter} at K {k13} / {k2} (K 1.5 .. 3.5 in half steps, 4 .. 6)")
        return _kind(kind).shards * int(inter) * rg, int(hidden) * rd
    if _GEO != (int(hidden), int(inter)):
        configure(hidden, inter)
    L = lib()
    rg = int(L.fexl3_row_bytes(type_byte(k13, "mul1", False), int(hidden)))
    rd = int(L.fexl3_row_bytes(type_byte(k2, "mul1", True), int(inter)))
    if rg <= 0 or rd <= 0:
        raise FormatStageRefused(f"cpu: the EXL3 kernel refuses the geometry {hidden} -> {inter} at K {k13} / {k2}")
    return 2 * int(inter) * rg, int(hidden) * rd


def register_ext(engine_lib, hidden: int, inter: int) -> None:
    """Hand the row functions to the tier engine (formhp_set_ext_kernel: gu, rows_dot, row_bytes, the arithmetic word): the fast
    kernel when it serves the boot's codebook (:func:`use_fast`), else the scalar one."""
    global _ACTIVE
    x3 = needs_x3()
    fast = not x3 and use_fast()
    configure(hidden, inter)
    cast = lambda f: ctypes.cast(f, ctypes.c_void_p)  # noqa: E731
    if x3:
        if _boot_codebook() != "mul1":
            raise FormatStageRefused(f"cpu: EXL3 experts of one matrix, with an activation limit or at a half-step rate, codebook {_boot_codebook()} have no CPU kernel (mul1 only)")
        X = configure_x3(hidden, inter)
        engine_lib.formhp_set_ext_kernel(cast(X.fexl3x_gu_rows), cast(X.fexl3x_rows_dot), cast(X.fexl3x_row_bytes), ARITH_FP32)
        engine_lib.formhp_set_ext_along(cast(X.fexl3x_slice), cast(X.fexl3x_close))      # cpu-input-1228: a decode round's experts are cut along their input
        _ACTIVE = "x3"
    elif fast:
        F = fast_lib()
        engine_lib.formhp_set_ext_kernel(cast(F.fexl3f_gu_rows), cast(F.fexl3f_rows_dot), cast(F.fexl3f_row_bytes), ARITH_INT8)
        _ACTIVE = "fast"
    else:
        L = lib()
        engine_lib.formhp_set_ext_kernel(cast(L.fexl3_gu_rows), cast(L.fexl3_rows_dot), cast(L.fexl3_row_bytes), ARITH_FP32)
        _ACTIVE = "scalar"
    # both kernels compute whole 128-row output blocks: the engine cuts its row ranges at block edges, so no block is computed twice
    engine_lib.formhp_set_ext_row_align(ROW_BLOCK)


def expert_forward(e, x: torch.Tensor, fast: Optional[bool] = None) -> torch.Tensor:
    """ONE expert on one thread: x [nt, hidden] -> fp32 [nt, hidden] (the reference driver of the row functions). ``fast`` None =
    the kernel the tier engine runs (the registered one; before any registration the one that would be)."""
    if int(getattr(e, "shards", 2)) == 1 or needs_x3(None, (e.k13, e.k2)):
        return _x3_forward(e, x)
    if _GEO != (int(e.n_embd), int(e.n_ff)):
        configure(e.n_embd, e.n_ff)
    if fast is None:
        fast = (_ACTIVE == "fast") if _ACTIVE else use_fast(e.codebook)
    xf = x.detach().to(torch.float32).contiguous()
    out = torch.empty((int(xf.shape[0]), int(e.n_embd)), dtype=torch.float32)
    gu, down = e.gu.contiguous(), e.down.contiguous()
    tg, td = type_byte(e.k13, e.codebook, False), type_byte(e.k2, e.codebook, True)
    if fast:
        F = fast_lib()
        if F is None or e.codebook != "mul1":
            raise FormatStageRefused(f"cpu: the fast EXL3 kernel does not serve this expert (codebook {e.codebook}; {fast_why()})")
        rc = F.fexl3f_expert_forward(tg, gu.data_ptr(), td, down.data_ptr(), xf.data_ptr(), int(xf.shape[0]), out.data_ptr())
    else:
        rc = lib().fexl3_expert_forward(tg, gu.data_ptr(), td, down.data_ptr(), xf.data_ptr(), int(xf.shape[0]), out.data_ptr())
    if rc != 0:
        raise FormatStageRefused(f"cpu: the EXL3 kernel refused the expert ({e.n_embd} -> {e.n_ff}, K {e.k13} / {e.k2})")
    return out


def _x3_forward(e, x: torch.Tensor, kind=None) -> torch.Tensor:
    """:func:`expert_forward` through the X3 kernel (:func:`needs_x3`)."""
    k = _kind(kind)
    if int(getattr(e, "shards", 2)) != int(k.shards):
        raise FormatStageRefused(f"cpu: rows of an EXL3 expert with {int(getattr(e, 'shards', 2))} first matrices under the expert kind {k.key} (no boot checkpoint?)")
    if e.codebook != "mul1":
        raise FormatStageRefused(f"cpu: the EXL3 X3 kernel reads mul1 only (codebook {e.codebook})")
    X = configure_x3(e.n_embd, e.n_ff, k)
    xf = x.detach().to(torch.float32).contiguous()
    out = torch.empty((int(xf.shape[0]), int(e.n_embd)), dtype=torch.float32)
    gu, down = e.gu.contiguous(), e.down.contiguous()
    if X.fexl3x_expert_forward(GATE_ABSENT if not k.gated else type_byte(e.k13, "mul1", False), type_byte(e.k13, "mul1", False), gu.data_ptr(), type_byte(e.k2, "mul1", True), down.data_ptr(), xf.data_ptr(),
                               int(xf.shape[0]), out.data_ptr()) != 0:
        raise FormatStageRefused(f"cpu: the EXL3 X3 kernel refused the expert ({e.n_embd} -> {e.n_ff}, K {e.k13} / {e.k2})")
    return out


def decode_inner(trellis: np.ndarray, codebook: str) -> np.ndarray:
    """T[in, out] fp32 of one trellis through the kernel's decode (the test against the reference codec)."""
    t = np.ascontiguousarray(trellis, dtype=np.int16)
    ki, no, w = (int(x) for x in t.shape)
    out = np.empty((ki * 16, no * 16), dtype=np.float32)
    rc = lib().fexl3_decode_inner(type_byte(codec.rate_of_words(w), codebook, False), t.ctypes.data, ki * 16, no * 16, out.ctypes.data)
    if rc != 0:
        raise FormatStageRefused("cpu: the EXL3 kernel refused the trellis")
    return out


def synthetic_rows(hidden: int, inter: int, k13: int, k2: int, g: torch.Generator, codebook: str = "mul1", shards: Optional[int] = None):
    """A random expert in the row form (every bit pattern; sign vectors at a SwiGLU-friendly scale)."""
    from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
    from flliper.srt.expfmt.kernel_impl import exl3_rows as xr

    def proj(k_in: int, n_out: int, k: int):
        tr = torch.randint(-32768, 32768, (k_in // 16, n_out // 16, int(16 * k)), generator=g, dtype=torch.int32).to(torch.int16)
        su = ((torch.rand(k_in, generator=g) * 0.5 + 0.75) * torch.where(torch.rand(k_in, generator=g) < 0.5, -1.0, 1.0)).to(torch.float16)
        sv = ((torch.rand(n_out, generator=g) * 0.02 + 0.01) * torch.where(torch.rand(n_out, generator=g) < 0.5, -1.0, 1.0)).to(torch.float16)
        return xa.projection(tr, su, sv, codebook)

    if (int(_kind().shards) if shards is None else int(shards)) == 1:
        return xr.rows_from_projections(None, proj(hidden, inter, k13), proj(inter, hidden, k2))
    return xr.rows_from_projections(proj(hidden, inter, k13), proj(hidden, inter, k13), proj(inter, hidden, k2))


def selftest(hidden: int = 256, inter: int = 128, k13: int = 4, k2: int = 4, seed: int = 21, fast: Optional[bool] = None) -> Tuple[bool, str]:
    """The CPU stage's boot self-test of the kernel the stage will run (``fast`` None = :func:`use_fast` of the boot's codebook): a
    synthetic expert against the float64 oracle of the reference codec (scalar: rel L2 < 1e-4; fast: < 5e-2, its int8 activations)
    and bit-equal whatever the token grouping. CPU only, a few ms at the default (small) geometry; restores the process geometry."""
    from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
    from flliper.srt.expfmt.kernel_impl import exl3_rows as xr

    keep = _GEO
    try:
        cb = _boot_codebook()
        if needs_x3():
            kind = _kind()
            g = torch.Generator().manual_seed(int(seed))
            rates = _boot_rates()
            k13, k2 = (rates[0], rates[1]) if rates else (min(codec.as_rate(k13), 3), min(codec.as_rate(k2), 3))
            e = synthetic_rows(hidden, inter, k13, k2, g, "mul1", kind.shards)
            x = (torch.randn(5, hidden, generator=g) * 3.0).to(torch.bfloat16).float()
            out = _x3_forward(e, x)
            wg, wu, wd = xa.slot_weights(xr.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), hidden, inter, k13, k2, "mul1"), 0)
            xd = x.double().numpy()
            ref = torch.from_numpy(xa.activation_f64(kind.shards)(None if wg is None else xd @ wg, xd @ wu) @ wd)
            rel = float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))
            for t in range(int(x.shape[0])):
                if not torch.equal(_x3_forward(e, x[t:t + 1]).view(torch.int32), out[t:t + 1].view(torch.int32)):
                    return False, f"token {t} alone differs from its group"
            return rel < X3_BOUND, (f"exl3 {'gated' if kind.gated else 'one-matrix'} {kind.key} K {k13}/{k2} {hidden}->{inter} rel_l2_vs_fp64={rel:.2e} (bound {X3_BOUND:.0e}) token groups bit-equal; "
                                    f"X3 kernel, int16 activations, isa {int(x3_lib().fexl3x_isa())}")
        if fast is None:
            fast = use_fast(cb)
        g = torch.Generator().manual_seed(int(seed))
        e = synthetic_rows(hidden, inter, k13, k2, g, cb if not fast else "mul1")
        x = (torch.randn(5, hidden, generator=g) * 0.6).to(torch.bfloat16).float()
        out = expert_forward(e, x, fast=fast)
        blk = xr.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), hidden, inter, k13, k2, e.codebook)
        wg, wu, wd = xa.slot_weights(blk, 0)
        xd = x.double().numpy()
        gv = xd @ wg
        ref = torch.from_numpy((gv / (1.0 + np.exp(-gv)) * (xd @ wu)) @ wd)
        rel = float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))
        for t in range(int(x.shape[0])):
            if not torch.equal(expert_forward(e, x[t:t + 1], fast=fast).view(torch.int32), out[t:t + 1].view(torch.int32)):
                return False, f"token {t} alone differs from its group"
        bound = FAST_BOUND if fast else SCALAR_BOUND
        kern = f"fast kernel ({fast_why()})" if fast else f"scalar kernel (fast: {fast_why()})"
        return rel < bound, (f"exl3 K {k13}/{k2} {hidden}->{inter} rel_l2_vs_fp64={rel:.2e} (bound {bound:.0e}) token groups bit-equal; "
                             f"{kern}")
    finally:
        if keep is not None and keep != _GEO:
            configure(*keep)


if __name__ == "__main__":   # python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast [--force]
    import sys
    import time

    if len(sys.argv) < 2 or sys.argv[1] != "build-fast":
        raise SystemExit("usage: python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast [--force]")
    _t0 = time.time()
    _so = build_fast_library(force="--force" in sys.argv[2:], log=lambda m: print(m, flush=True))
    _ok, _why = selftest(fast=True)
    print(f"[exl3-cpu] {_so} ({os.path.getsize(_so)} B) in {time.time() - _t0:.0f}s; selftest={'PASSED' if _ok else 'FAILED'} {_why}", flush=True)
    raise SystemExit(0 if _ok else 1)
