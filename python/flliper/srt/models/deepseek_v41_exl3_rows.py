# SPDX-License-Identifier: Apache-2.0
"""The packed products of a round of 6, 8 or 12 tokens of DeepSeek-V4.1 by a kernel that reads the matrix as fast as the card can (layers/moe/formhp_csrc/formhp_exl3_rows.cuh).

WHY. ExLlamaV3's kernels for few rows take a round's products of one to four tokens (deepseek_v41_few_rows) and save 20 to 23 us a block, as much for four tokens as for one (5090). They end there because
each of a block's four warps writes one row of the answer. Answers in code are mostly rounds of eight tokens.

WHAT. The same kernel after ExLlamaV3's text, whose warps write their rows in turns. It is asked where :func:`deepseek_v41_few_rows.settle` found it right and faster at the start, for this shape and number of tokens.

THE WORKSPACE is made here and not the library's: one for the shared expert, which runs on a side stream, and one for everything else, so no two launches ever share one. The plan books both (:func:`booked_mib`).

Third-party project: ExLlamaV3 1.7.5 (MIT, turboderp-org), see the header of the kernel.

``FLLIPER_DS41_EXL3_ROWS`` = 1 (default) | 0: these rounds' products by the fixed launch, as before; ``FLLIPER_DS41_FEW_ROWS=0`` switches both off. Read once, at the start."""

from __future__ import annotations

import ctypes
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_vram_ledger import EXL3_WIDE_ROWS_WORKSPACE_MIB
from flliper.srt.models import deepseek_v41_small as S

MARK, ENV = "DS41-EXL3-ROWS", "FLLIPER_DS41_EXL3_ROWS"
MAKEFILE = "formhp_exl3_rows.mk"
#: as deepseek_v41_small.KINDS
KINDS = {"cuda": ("libformhp_exl3_rows", "XR_SO", "formhp_exl3_rows.cu", "formhp_exl3_rows"), "sim": ("libformhp_exl3_rows_sim", "XR_SIM_SO", "formhp_exl3_rows_sim.cpp", "formhp_exl3_rows_sim")}
#: the numbers of tokens it is compiled for, and words of a tile (16 times the bits)
TOKENS, WORDS = (6, 8, 12), (80, 96)
#: matrices of a launch; parts of 128 input values a slice may have for one row (kMats, kSliceCap); a workspace: counters, one for 128 columns (kColumns), and partial sums in
#: the rest of what the main ledger gives it
MATS, SLICE, COLUMNS = 8, 64, 4096
ROOM = (EXL3_WIDE_ROWS_WORKSPACE_MIB << 18) - COLUMNS


class Rows(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p * MATS) for n in ("B", "suh", "svh", "C")), *((n, ctypes.c_void_p) for n in ("A", "counters", "partials")), ("n", ctypes.c_int32 * MATS), ("ld", ctypes.c_int32 * MATS),
                ("room", ctypes.c_int64), *((n, ctypes.c_int32) for n in ("mats", "M", "k", "widest", "bits", "apart", "fp32", "split"))]


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def build_library(kind: str = "cuda", extra: str = "") -> str:
    """What ``flliper.srt.prebuild`` calls."""
    return S.build_library(kind, extra, MAKEFILE, KINDS)


def booked_mib() -> int:
    """MiB of the two workspaces."""
    return 2 * EXL3_WIDE_ROWS_WORKSPACE_MIB if on() else 0


def takes(k: int, out: Sequence[int], words: int, tokens: int) -> bool:
    if tokens not in TOKENS or words not in WORDS or not 1 <= len(out) <= MATS or k % 128 or any(n % 128 for n in out):
        return False
    wide, least = len(out) * max(out), -(-(k // 128) // max(1, SLICE // tokens))          # (columns of a launch; slices the shared memory asks for)
    return wide // 128 <= COLUMNS and least <= 32 and (least == 1 or ROOM // (tokens * wide) >= least)


def misplaced(packed: Dict[str, Dict[str, torch.Tensor]]) -> str:
    """"" or the first packed matrix of the text model that does not lie as the kernel wants it: a round is recorded behind the comparison, which goes through some of the blocks only, and a refusal there would end the
    start."""
    for name, p in packed.items():
        if name.startswith("layers.") and (int(p["trellis"].data_ptr()) & 15 or (int(p["suh"].data_ptr()) | int(p["svh"].data_ptr())) & 7 or not all(v.is_contiguous() for v in p.values())):
            return f"{name} lies in pieces or off its 16 bytes"
    return ""


class Wide:
    """The launch of one card (a test: of the host simulation, ``kind`` = "sim")."""

    def __init__(self, device: Any, kind: str = "cuda"):
        lib, name = ctypes.CDLL(build_library(kind)), KINDS[kind][3]
        self.lib, self._launch = lib, getattr(lib, name + "_launch")
        if getattr(lib, name + "_abi")() != ctypes.sizeof(Rows):
            raise RuntimeError(f"ABI drift: {getattr(lib, name + '_abi')()} bytes in the library, {ctypes.sizeof(Rows)} here")
        self._launch.argtypes, self._launch.restype = [ctypes.POINTER(Rows), ctypes.c_void_p], ctypes.c_int
        #: of the main stream's products, of the shared expert's
        self.work: Dict[bool, Tuple[torch.Tensor, torch.Tensor]] = {
            side: (torch.zeros(COLUMNS, dtype=torch.int32, device=device), torch.empty(ROOM, dtype=torch.float32, device=device)) for side in (False, True)}
        #: slices of the last launch
        self.split = 0

    def launch(self, a: torch.Tensor, packs: Sequence[Dict[str, torch.Tensor]], outs: Sequence[torch.Tensor], side: bool = False, split: int = 0) -> int:
        """``outs[i]`` [T, n] = ``a`` fp16 [T, k] times matrix i, or ``a[i]`` of [mats, T, k]; fp32 or fp16, all alike. ``side`` = the shared expert's workspace; ``split`` = slices, 0 = as the launch chooses. -> 0."""
        T, k, first = int(a.shape[-2]), int(a.shape[-1]), packs[0]["trellis"]
        out, words = [int(p["trellis"].shape[1]) * 16 for p in packs], int(first.shape[2])
        if not takes(k, out, words, T) or a.dtype != torch.float16 or not a.is_contiguous() or a.dim() == 3 and int(a.shape[0]) != len(packs) or len(outs) != len(packs) or outs[0].dtype not in (torch.float16, torch.float32) or any(
                y.dtype != outs[0].dtype or tuple(y.shape) != (T, n) or not y.is_contiguous() or tuple(p["trellis"].shape) != (k // 16, n // 16, words) or not all(v.is_contiguous() for v in p.values())
                for y, p, n in zip(outs, packs, out)):
            raise ValueError(f"{MARK}: {tuple(a.shape)} {a.dtype} times {[tuple(p['trellis'].shape) for p in packs]} into {[(tuple(y.shape), y.dtype) for y in outs]}")
        counters, partials = self.work[side]
        r = Rows(A=a.data_ptr(), counters=counters.data_ptr(), partials=partials.data_ptr(), room=ROOM, mats=len(packs), M=T, k=k, widest=max(out), bits=words // 16, apart=int(a.dim() == 3), fp32=int(outs[0].dtype == torch.float32),
                 split=int(split))
        for i, (p, y, n) in enumerate(zip(packs, outs, out)):
            r.B[i], r.suh[i], r.svh[i], r.C[i], r.n[i], r.ld[i] = p["trellis"].data_ptr(), p["suh"].data_ptr(), p["svh"].data_ptr(), y.data_ptr(), n, n
        code = self._launch(ctypes.byref(r), torch.cuda.current_stream(a.device).cuda_stream if a.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'the kernel does not take its arguments' if code == -1 else 'no number of slices fits' if code == -2 else f'the launch failed, CUDA error {code}'}")
        self.split = int(r.split)
        return 0


def of(device: torch.device) -> Tuple[Optional[Wide], str]:
    """(the launch, "") or (None, why not)."""
    if not on():
        return None, f"{ENV}=0"
    try:
        return Wide(device), ""
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        return None, f"{type(exc).__name__}: {str(exc).strip()[:300]}"
