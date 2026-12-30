# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the CPU tier's GGUF kernel (csrc/formhp_gguf_cpu.cpp) -- build, load, call.

The CPU rows of a GGUF expert are the checkpoint's own ggml block rows (:class:`GgufCpuRows`: gate / up / down uint8
[R, row_bytes] + the three ggml type ids) -- no conversion at all between the checkpoint, the store and the kernel.

Arithmetic (``FLLIPER_FORMHP_GGUF_ARITH``):
``llama`` (default) with ``FLLIPER_FORMHP_GGUF_CPU_ROUND=32`` (default): the activations rounded as the cards round them, one factor for 32 values, for IQ1_S and IQ2_XXS (csrc/formhp_gguf_rows32.cpp) -- an expert is the same
wherever it lies. Any other type, and all of them with ``FLLIPER_FORMHP_GGUF_CPU_ROUND=256``: ggml-cpu's number handling: the fp32 activation quantised once per token to the weight type's vec_dot_type
(q8_0 / q8_1 / q8_K) and ggml's own vec_dot / swiglu (vendored verbatim), the i-quants by Basalt's rows of the same arithmetic for
several tokens at once (csrc/third_party/basalt); ``a16`` (measurement switch) = ggml's reference to_float + a fixed-order fp32 FMA dot (the
line's W4A16 order) and the line's deterministic SwiGLU.

Same build pattern as layers/moe/formhp_cpu_nvfp4_avx2.py (gcc/g++ -O3 -mavx2 -mfma -mf16c, ctypes, cache by source hash).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from flliper.srt import formhp_cpu_lib_cache as _libs

__all__ = ["GgufCpuRows", "lib", "build_library", "supported", "row_bytes", "to_float", "rows_dot", "gu_rows", "expert_forward",
           "quantize_act", "arith_from_env", "ARITH_LLAMA", "ARITH_A16", "ARITH_GGML", "ARITH_CARD", "ARITH_FINE", "prompt_arith", "configure", "exact_forward", "card_forward", "rows_said",
           "rows_from_projections", "projections_from_rows"]

_EXPFMT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSRC_DIR = os.path.join(_EXPFMT, "csrc")
CSRC = os.path.join(_CSRC_DIR, "formhp_gguf_cpu.cpp")
GLUE = os.path.join(_CSRC_DIR, "formhp_ggml_glue.c")
_VENDOR = os.path.join(_CSRC_DIR, "ggml_vendor")
_BASALT = os.path.join(_CSRC_DIR, "third_party", "basalt")
#: (source, flags of its own): Basalt's rows of the i-quants (MIT), each in a file of its own as there; IQ1's once more with the indices by ``pdep`` (taken where the processor has a fast one); ours with the cards' rounding, twice for the same reason
ROWS_CXX = ((os.path.join(_CSRC_DIR, "formhp_gguf_iq1_avx2.cpp"), ()), (os.path.join(_CSRC_DIR, "formhp_gguf_iq1_avx2.cpp"), ("-mbmi2", "-DFGGUF_BMI2")), (os.path.join(_CSRC_DIR, "formhp_gguf_iq2_avx2.cpp"), ()), (os.path.join(_CSRC_DIR, "formhp_gguf_rows32.cpp"), ()), (os.path.join(_CSRC_DIR, "formhp_gguf_rows32.cpp"), ("-mbmi2", "-DFGGUF_BMI2")),
            (os.path.join(_CSRC_DIR, "formhp_gguf_rows16.cpp"), ()), (os.path.join(_CSRC_DIR, "formhp_gguf_rows16.cpp"), ("-mbmi2", "-DFGGUF_BMI2")))
_MOE_CSRC = os.path.join(os.path.dirname(_EXPFMT), "layers", "moe", "formhp_csrc")
#: the vendored ggml translation units (verbatim llama.cpp sources, MIT) linked into the kernel library
VENDOR_C = tuple(os.path.join(_VENDOR, "src", p) for p in ("ggml-quants.c", "ggml-cpu/quants.c", "ggml-cpu/arch/x86/quants.c"))
VENDOR_CXX = (os.path.join(_VENDOR, "src", "ggml-cpu", "vec.cpp"),)
_INCLUDES = [os.path.join(_VENDOR, "include"), os.path.join(_VENDOR, "src"), os.path.join(_VENDOR, "src", "ggml-cpu"), _MOE_CSRC, _CSRC_DIR, _BASALT]
ARCH = ["-O3", "-mavx2", "-mfma", "-mf16c", "-fPIC", "-pthread"]
CFLAGS = ["-std=gnu11"] + ARCH          # llama.cpp builds ggml's C sources as C11 with GNU extensions
CXXFLAGS = ["-std=c++20"] + ARCH
#: arithmetic of the CPU tier (csrc ARITH_*): 0 = llama.cpp's (q8 activations + ggml vec_dot), 1 = A16 (measurement), 2 = llama.cpp's by ggml's vec_dot alone, one token at a time (what the tests hold 0 against),
#: 3 = the cards' rounding where there are rows for it, else 0 (default), 4 = activations of 15 bits where there are rows for them, else 3 (a prompt's experts: :func:`prompt_arith`)
ARITH_LLAMA, ARITH_A16, ARITH_GGML, ARITH_CARD, ARITH_FINE = 0, 1, 2, 3, 4
ABI = 7
#: rows of the last and smallest pieces of a run (the pool cuts large ones first; ``FLLIPER_FORMHP_CPU_BIG_PIECES`` = 0: all of 48 KiB)
LAST_ROWS = 16

ENV_PROMPT = "FLLIPER_FORMHP_GGUF_CPU_PROMPT"

_LIB: Optional[ctypes.CDLL] = None
_LOCK = threading.Lock()


@dataclass
class GgufCpuRows:
    """One GGUF expert in the CPU tier's row form = the checkpoint's block rows, in the duck type of ``ExpertGGML`` (``gu`` = gate
    rows then up rows, ``down``, factors ``sg/su/sd`` = 1.0 -- the scales live in the blocks): ``gu`` is uint8 [2I, rb] when gate and
    up share a type, else the flat bytes of gate [I, rb_g] followed by up [I, rb_u]; ``down`` uint8 [H, rb_d]."""

    gu: torch.Tensor
    down: torch.Tensor
    tg: int
    tu: int
    td: int
    n_embd: int
    n_ff: int
    sg: float = 1.0
    su: float = 1.0
    sd: float = 1.0

    @property
    def rb_g(self) -> int:
        return row_bytes(self.tg, self.n_embd)

    @property
    def rb_u(self) -> int:
        return row_bytes(self.tu, self.n_embd)

    @property
    def gate(self) -> torch.Tensor:
        return self.gu.reshape(-1)[: self.n_ff * self.rb_g].view(self.n_ff, self.rb_g)

    @property
    def up(self) -> torch.Tensor:
        o = self.n_ff * self.rb_g
        return self.gu.reshape(-1)[o: o + self.n_ff * self.rb_u].view(self.n_ff, self.rb_u)

    def nbytes(self) -> int:
        return int(self.gu.numel() + self.down.numel())

    @property
    def types(self):
        return (self.tg, self.tu, self.td)

    @property
    def fmt_word(self) -> int:
        """The tier library's format word (formhp_nvfp4_avx2.cpp fmt_ext): bit 24 + gate | up << 8 | down << 16."""
        return (1 << 24) | int(self.tg) | (int(self.tu) << 8) | (int(self.td) << 16)

    def with_buffers(self, gu: torch.Tensor, down: torch.Tensor) -> "GgufCpuRows":
        return GgufCpuRows(gu, down, self.tg, self.tu, self.td, self.n_embd, self.n_ff, self.sg, self.su, self.sd)


def _cache_dir(cxx: str) -> str:
    """The CPU libraries' one directory, bound to the compiler (formhp_cpu_lib_cache)."""
    return _libs.lib_dir(cxx)


def _hash_sources() -> str:
    h = hashlib.sha256()
    for p in (CSRC, GLUE) + VENDOR_C + VENDOR_CXX + tuple(s for s, _f in ROWS_CXX):
        with open(p, "rb") as f:
            h.update(f.read())
    for d in _INCLUDES:
        for name in sorted(os.listdir(d)):
            fp = os.path.join(d, name)
            if os.path.isfile(fp) and name.endswith((".h", ".hpp", ".inc")):
                with open(fp, "rb") as f:
                    h.update(f.read())
    h.update(" ".join(CFLAGS + CXXFLAGS + [x for _s, f in ROWS_CXX for x in f]).encode())
    return h.hexdigest()[:16]


def build_library(force: bool = False) -> str:
    """Compile the vendored ggml units (gcc, gnu11) + the glue + the kernel (g++) into one .so, once per source hash."""
    cc = os.environ.get("CC") or shutil.which("gcc")
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cc is None or cxx is None:
        raise RuntimeError("gcc / g++ not found; the GGUF CPU tier kernel needs a C11 and a C++20 compiler")
    so = os.path.join(_cache_dir(cxx), f"libformhp_gguf_cpu_{_hash_sources()}.so")
    if _libs.ready(so, force):
        return so
    inc = [f"-I{d}" for d in _INCLUDES]
    with tempfile.TemporaryDirectory(prefix="fgguf_build_") as td:
        objs = []
        for i, src in enumerate(VENDOR_C + (GLUE,)):
            o = os.path.join(td, f"c{i}.o")
            r = subprocess.run([cc, *CFLAGS, *inc, "-c", src, "-o", o], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"GGUF CPU kernel build failed ({os.path.basename(src)}):\n{r.stderr[-4000:]}")
            objs.append(o)
        for i, (src, own) in enumerate(tuple((s, ()) for s in VENDOR_CXX + (CSRC,)) + ROWS_CXX):
            o = os.path.join(td, f"x{i}.o")
            r = subprocess.run([cxx, *CXXFLAGS, *own, *inc, "-c", src, "-o", o], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"GGUF CPU kernel build failed ({os.path.basename(src)}):\n{r.stderr[-4000:]}")
            objs.append(o)
        tmp = so + f".{os.getpid()}.tmp"
        r = subprocess.run([cxx, "-shared", "-pthread", *objs, "-o", tmp, "-lm"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"GGUF CPU kernel link failed:\n{r.stderr[-4000:]}")
        _libs.publish(tmp, so)
    return so


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is None:
            L = _libs.load(build_library)
            vp, ci, cf, cs, cll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t, ctypes.c_longlong
            if L.fgguf_abi_version() != ABI:
                raise RuntimeError("formhp_gguf_cpu ABI drift")
            L.fgguf_init()
            L.fgguf_supported.argtypes = [ci]
            L.fgguf_vec_dot_type.argtypes = [ci]
            L.fgguf_quantize_act.argtypes = [ci, vp, vp, cll, ci]
            L.fgguf_row_bytes.argtypes = [ci, cll]
            L.fgguf_row_bytes.restype = cll
            L.fgguf_to_float.argtypes = [ci, vp, vp, cll]
            L.fgguf_rows_dot.argtypes = [ci, vp, cs, ci, vp, ci, vp, ci, ci, cf, ci]
            L.fgguf_gu_rows.argtypes = [ci, vp, cs, ci, vp, cs, ci, vp, ci, vp, ci, ci, ci]
            L.fgguf_expert_forward.argtypes = [ci, vp, ci, vp, ci, vp, ci, ci, vp, ci, vp, ci]
            L.fgguf_configure.argtypes, L.fgguf_limit.restype, L.fgguf_rows_kind.argtypes, L.fgguf_pdep.argtypes, L.fgguf_pdep.restype, L.fgguf_keep.argtypes, L.fgguf_keep.restype = [cf], cf, [ci, ci], [ci], None, [ci], None
            _LIB = L
    return _LIB


def configure(kind) -> ctypes.CDLL:
    """The library told what the model's experts compute between the two GEMMs (``registry.ExpertKind``): gated SwiGLU, gate and up bounded where the model says so (``clamp``: DeepSeek-V4.1's ``swiglu_limit`` 10).
    An expert beyond the bound would be computed wrongly without a word, so another kind is refused by name."""
    if not kind.gated:
        raise ValueError(f"the GGUF CPU kernel computes gated SwiGLU experts, not {kind.key}")
    if lib().fgguf_configure(float(kind.clamp)) != 0:
        raise ValueError(f"the GGUF CPU kernel takes no bound of {kind.clamp}")
    return lib()


def supported(t: int) -> bool:
    return bool(lib().fgguf_supported(int(t)))


def row_bytes(t: int, n: int) -> int:
    """Bytes of one row of ``n`` values of ggml type ``t`` (gguf-py's table; ValueError for an unknown type / ragged row)."""
    from flliper.srt.expfmt.formats.gguf_types import row_bytes as _rb

    return _rb(t, n)


def to_float(t: int, blocks: torch.Tensor, n_cols: int) -> torch.Tensor:
    """ggml's reference to_float of a [R, row_bytes] block matrix -> fp32 [R, n_cols] (exact ggml values)."""
    b = blocks.contiguous()
    if b.dtype != torch.uint8 or b.device.type != "cpu":
        raise ValueError("to_float takes CPU uint8 block rows")
    rows = b.numel() // row_bytes(t, n_cols)
    out = torch.empty((rows, n_cols), dtype=torch.float32)
    if lib().fgguf_to_float(int(t), b.data_ptr(), out.data_ptr(), rows * n_cols) != 0:
        raise ValueError(f"ggml type {t}: to_float refused")
    return out


def _ptrs(rows: Sequence[torch.Tensor]):
    arr = (ctypes.c_void_p * len(rows))()
    for i, r in enumerate(rows):
        arr[i] = r.data_ptr()
    return arr


def arith_from_env() -> int:
    """``FLLIPER_FORMHP_GGUF_ARITH`` = ``llama`` (default: q8 activations) | ``a16`` (measurement), and for the first ``FLLIPER_FORMHP_GGUF_CPU_ROUND`` = ``32`` (default: a factor for 32 values, as the cards) | ``256`` (as ggml's
    processor code)."""
    v = str(os.environ.get("FLLIPER_FORMHP_GGUF_ARITH", "llama") or "llama").strip().lower()
    if v not in ("llama", "a16"):
        raise ValueError(f"FLLIPER_FORMHP_GGUF_ARITH={v!r} (llama|a16)")
    n = str(os.environ.get("FLLIPER_FORMHP_GGUF_CPU_ROUND", "32") or "32").strip()
    if n not in ("32", "256"):
        raise ValueError(f"FLLIPER_FORMHP_GGUF_CPU_ROUND={n!r} (32|256)")
    return ARITH_A16 if v == "a16" else ARITH_CARD if n == "32" else ARITH_LLAMA


def prompt_arith() -> int:
    """The arithmetic of a prompt's experts: activations of 15 bits, as fine as the fp16 of every card there (``FLLIPER_FORMHP_GGUF_CPU_PROMPT`` = ``16``, default), or the rounds' (``8``). With 8 bits a difference of 1e-3 between two
    rows that come in is one of 9e-3 between those that go out, so two readings of one text drifted apart by nothing but which experts had lain in RAM."""
    v = str(os.environ.get(ENV_PROMPT, "16") or "16").strip()
    if v not in ("16", "8"):
        raise ValueError(f"{ENV_PROMPT}={v!r} (16|8)")
    a = arith_from_env()
    return ARITH_FINE if v == "16" and a == ARITH_CARD else a


def rows_said(types: Sequence[int], arith: Optional[int] = None) -> str:
    """For the start's line: how the rows of these weight types are computed."""
    from flliper.srt.expfmt.formats.gguf_types import ggml_type

    a = arith_from_env() if arith is None else int(arith)
    if a == ARITH_A16:
        return "fp32 activations"
    how = ("ggml's vec_dot", "Basalt's rows of ggml's arithmetic", "Basalt's rows of ggml's arithmetic with pdep", "activations rounded as on the cards, a factor for 32 values", "activations of 15 bits")
    kinds = {int(t): int(lib().fgguf_rows_kind(int(t), a)) for t in types}
    return "; ".join(f"{', '.join(ggml_type(t).name for t in sorted(kinds) if kinds[t] == k)}: {how[k]}" for k in sorted(set(kinds.values()), reverse=True))


def quantize_act(t: int, x: torch.Tensor, arith: int = ARITH_LLAMA) -> torch.Tensor:
    """ggml's quantize_row_q8_* of fp32 [n] to the vec_dot_type of weight type ``t`` -> raw uint8 bytes (tests / parity)."""
    x = x.to(torch.float32).contiguous()
    n = int(x.numel())
    vdt = int(lib().fgguf_vec_dot_type(int(t)))
    out = torch.empty(n // {8: 32, 9: 32, 15: 256}[vdt] * {8: 34, 9: 36, 15: 292}[vdt], dtype=torch.uint8)
    if lib().fgguf_quantize_act(int(t), x.data_ptr(), out.data_ptr(), n, int(arith)) != 0:
        raise ValueError(f"quantize_act refused (type {t}, n {n})")
    return out


def rows_dot(t: int, w: torch.Tensor, x: torch.Tensor, r0: int = 0, r1: Optional[int] = None, scale: float = 1.0,
             out: Optional[torch.Tensor] = None, arith: Optional[int] = None) -> torch.Tensor:
    """out[t, r] = scale * (w[r] . x[t]) for rows r0..r1 of ``w`` (uint8 [R, rb]); ``x`` fp32 [T, n]; ``arith`` None = env."""
    x, w = x.to(torch.float32).contiguous(), w.contiguous()      # (held by name: the kernel gets addresses)
    T, n = int(x.shape[0]), int(x.shape[1])
    R = int(w.shape[0])
    r1 = R if r1 is None else int(r1)
    if out is None:
        out = torch.zeros((T, R), dtype=torch.float32)
    rc = lib().fgguf_rows_dot(int(t), w.data_ptr(), int(w.shape[1]), n, _ptrs([x[i] for i in range(T)]), T,
                              _ptrs([out[i] for i in range(T)]), int(r0), r1, float(scale),
                              arith_from_env() if arith is None else int(arith))
    if rc != 0:
        raise ValueError(f"fgguf_rows_dot refused (type {t}, w {tuple(w.shape)}, n {n})")
    return out


def gu_rows(e: GgufCpuRows, x: torch.Tensor, r0: int = 0, r1: Optional[int] = None, arith: Optional[int] = None) -> torch.Tensor:
    """silu(gate x) * up x for rows r0..r1 -> fp32 [T, n_ff]."""
    x = x.to(torch.float32).contiguous()
    T = int(x.shape[0])
    ff = torch.zeros((T, e.n_ff), dtype=torch.float32)
    rc = lib().fgguf_gu_rows(e.tg, e.gate.data_ptr(), e.rb_g, e.tu, e.up.data_ptr(), e.rb_u, e.n_embd,
                             _ptrs([x[i] for i in range(T)]), T, _ptrs([ff[i] for i in range(T)]), int(r0),
                             e.n_ff if r1 is None else int(r1), arith_from_env() if arith is None else int(arith))
    if rc != 0:
        raise ValueError("fgguf_gu_rows refused")
    return ff


def expert_forward(e: GgufCpuRows, x: torch.Tensor, arith: Optional[int] = None) -> torch.Tensor:
    """down(silu(gate x) * up x) of ONE expert, single thread -> fp32 [T, n_embd] (the reference driver of the tests)."""
    x = x.to(torch.float32).contiguous()
    T = int(x.shape[0])
    out = torch.empty((T, e.n_embd), dtype=torch.float32)
    rc = lib().fgguf_expert_forward(e.tg, e.gate.data_ptr(), e.tu, e.up.data_ptr(), e.td, e.down.data_ptr(), e.n_embd, e.n_ff,
                                    x.data_ptr(), T, out.data_ptr(), arith_from_env() if arith is None else int(arith))
    if rc != 0:
        raise ValueError("fgguf_expert_forward refused")
    return out


def exact_forward(e: GgufCpuRows, x: torch.Tensor, limit: float = 0.0):
    """The definition of an expert in fp64 over ggml's own decoded rows: ``down(silu(min(gate x, limit)) * clip(up x, -limit, limit))``, ``limit`` 0 = none. -> (that [T, n_embd], gate x, up x). What a kernel is held against."""
    g, u, d = (to_float(t, w, n).double() for t, w, n in ((e.tg, e.gate, e.n_embd), (e.tu, e.up, e.n_embd), (e.td, e.down, e.n_ff)))
    a, b = x.double() @ g.T, x.double() @ u.T
    p, q = (a.clamp(max=limit), b.clamp(-limit, limit)) if limit > 0 else (a, b)
    return (p * torch.sigmoid(p) * q) @ d.T, a, b


def card_rounded(x: torch.Tensor) -> torch.Tensor:
    """``x`` [T, n] as the cards' kernels take it (formhp_gguf_routed.cuh ``quantize``): 32 values share a factor in fp16, the largest magnitude is code 127."""
    y = x.float().reshape(len(x), -1, 32)
    d = (y.abs().amax(-1, keepdim=True) / 127).clamp(max=65504.0).half().float()
    return (torch.where(d > 0, y / d, torch.zeros_like(y)).round().clamp(-127, 127) * d).reshape(x.shape)


def card_forward(e: GgufCpuRows, x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """What a card makes of an expert: :func:`exact_forward` with the activations rounded in front of both products. -> [T, n_embd], fp64"""
    g, u, d = (to_float(t, w, n).double() for t, w, n in ((e.tg, e.gate, e.n_embd), (e.tu, e.up, e.n_embd), (e.td, e.down, e.n_ff)))
    v = card_rounded(x).double()
    a, b = v @ g.T, v @ u.T
    p, q = (a.clamp(max=limit), b.clamp(-limit, limit)) if limit > 0 else (a, b)
    return card_rounded(p * torch.sigmoid(p) * q).double() @ d.T


def rows_from_projections(gate, up, down) -> GgufCpuRows:
    """Canonical GGUF projections (codes uint8 [R, rb], extra = ggml type) -> the CPU rows: the SAME bytes (one contiguous copy)."""
    tg, tu, td = int(gate[5]), int(up[5]), int(down[5])
    n_ff = int(gate[0].shape[0])
    n_embd = int(down[0].shape[0])
    if int(gate[0].shape[1]) != row_bytes(tg, n_embd) or int(up[0].shape[1]) != row_bytes(tu, n_embd):
        raise ValueError(f"gate / up rows do not match their ggml types at n_embd = rows of down (gate {tuple(gate[0].shape)} "
                         f"t{tg}, up {tuple(up[0].shape)} t{tu}, down {tuple(down[0].shape)} t{td}: row bytes want "
                         f"{row_bytes(tg, n_embd)}/{row_bytes(tu, n_embd)})")
    if tg == tu:
        gu = torch.cat([gate[0], up[0]], 0).contiguous()
    else:
        gu = torch.cat([gate[0].reshape(-1), up[0].reshape(-1)]).contiguous()
    return GgufCpuRows(gu, down[0].contiguous(), tg, tu, td, n_embd, n_ff)


def projections_from_rows(e: GgufCpuRows):
    """Exact inverse of :func:`rows_from_projections` (copies)."""
    from flliper.srt.expfmt.record import Projection

    def p(w, t):
        w = w.contiguous().clone()
        return Projection(w, torch.empty((int(w.shape[0]), 0), dtype=torch.uint8), 1.0, None, None, int(t))

    return p(e.gate, e.tg), p(e.up, e.tu), p(e.down, e.td)
