# SPDX-License-Identifier: Apache-2.0
"""GGUF experts for the large pieces of a prompt, through the way the EXL3 experts take there (``exl3_recon.add_experts``: ExLlamaV3 v1.7.5's "ragged" products, MIT): a few experts at a time are unpacked to fp16 and all rows of each
are multiplied with it in one launch a projection. The gathering, the products, the activation with its limit, the buffers and the counting are that way's own; of ours is what fills a matrix (formhp_csrc/formhp_gguf_unpack.cuh), and
:class:`Ext`, which stands where that way calls for EXL3's unpacking.

The activations stay in fp16, no 8 bits in between: its sums are nearer to the exact ones than the MMQ's, and as far from those as the MMQ is from the exact ones (about 1 %)."""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.kernel_impl import exl3_recon, gguf_routed

MARK = "GGUF-UNPACK"

logger = logging.getLogger(__name__)
_LOCK = threading.RLock()
#: a card -> "" its launch was right, else why the card is refused, at every call
_SOUND: Dict[str, str] = {}


class Args(ctypes.Structure):
    _fields_ = [("first", ctypes.c_void_p), ("out", ctypes.c_void_p), *((n, ctypes.c_int32) for n in ("matrices", "rows", "cols", "type"))]


def _library(device: torch.device) -> Any:
    kind = gguf_routed.kind_of(device)
    lib = gguf_routed.load(kind) if kind is not None else None
    if lib is None:
        raise RuntimeError(f"{MARK}: no library for {device}")
    if lib.formhp_gguf_unpack_abi() != ctypes.sizeof(Args):
        raise RuntimeError(f"{MARK}: ABI drift: library {lib.formhp_gguf_unpack_abi()} bytes, python {ctypes.sizeof(Args)}")
    lib.formhp_gguf_unpack_run.argtypes, lib.formhp_gguf_unpack_run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
    if device.type == "cuda":
        sound(device, lib)
    return lib


def sound(device: torch.device, lib: Any) -> None:
    """Right or not at all: the first call of a process on a card unpacks made-up matrices of both types and holds them against the formats' definition (``gguf_routed.unpack``, none of the kernel's code). A card that answers otherwise is
    refused by name, now and at every later call: a pipeline is not opened over it, and no sum is wrong in silence."""
    key = str(torch.device("cuda", torch.cuda.current_device()) if device.type == "cuda" and device.index is None else device)
    with _LOCK:
        if key not in _SOUND:
            try:
                off = {t: _probe(device, lib, t) for t in gguf_routed.TYPES}
            except torch.OutOfMemoryError:                       # (says nothing about the launch: the next call looks again)
                raise
            except Exception as exc:  # noqa: BLE001 -- kept as the reason
                _SOUND[key] = f"{type(exc).__name__}: {str(exc)[:400]}"
            else:
                _SOUND[key] = "" if all(v < 1e-3 for v in off.values()) else "it does not say what the formats say"
                (logger.error if _SOUND[key] else logger.info)("%s %s on %s: %s from the formats' definition", MARK, "WRONG" if _SOUND[key] else "right", key, ", ".join(f"type {t} {v:.1e}" for t, v in off.items()))
        if _SOUND[key]:
            raise RuntimeError(f"{MARK}: this card was refused at its first call: {_SOUND[key]}")


def _probe(device: torch.device, lib: Any, t: int) -> float:
    """How far two of three matrices [320 rows, 1024 values], in an order of their own, are from what they have to be; the third one, which nobody asks for, has scales that are no numbers."""
    b = gguf_routed.made(t, 3, 320, 1024, 0.02, torch.Generator("cpu").manual_seed(t))
    b[1] = 255
    on, order = b.to(device), (2, 0)
    w = torch.zeros((2, 1024, 320), dtype=torch.float16, device=device)
    _launch(lib, torch.tensor([on.data_ptr() + e * int(on.stride(0)) for e in order], dtype=torch.int64, device=device), w, t)
    got, want = w.float().cpu(), torch.stack([gguf_routed.unpack(b[e], t).T for e in order])
    off = float((got - want).norm() / want.norm())
    return off if off == off else float("inf")


def unpack(first: torch.Tensor, w: torch.Tensor, ggml_type: int) -> None:
    """``w`` fp16 [n, in, rows] = the matrices whose first rows lie at the addresses ``first`` (int64 [n], on the card), turned."""
    n, cols, rows = (int(v) for v in w.shape)
    if w.dtype != torch.float16 or not w.is_contiguous() or first.dtype != torch.int64 or int(first.numel()) != n or not first.is_contiguous():
        raise ValueError(f"{MARK}: {tuple(first.shape)} addresses for {w.dtype} {tuple(w.shape)}")
    _launch(_library(w.device), first, w, ggml_type)


def _launch(lib: Any, first: torch.Tensor, w: torch.Tensor, ggml_type: int) -> None:
    n, cols, rows = (int(v) for v in w.shape)
    a = Args(first.data_ptr(), w.data_ptr(), n, rows, cols, int(ggml_type))
    if w.is_cuda:
        with torch.cuda.device(w.device):
            code = lib.formhp_gguf_unpack_run(ctypes.byref(a), torch.cuda.current_stream(w.device).cuda_stream)
    else:
        code = lib.formhp_gguf_unpack_run(ctypes.byref(a), None)
    if code:
        raise RuntimeError(f"{MARK}: the launch failed ({'arguments it does not take' if code == -1 else f'CUDA error {code}'})")


class Ext:
    """The module ``add_experts`` calls, with GGUF blocks in the place of EXL3's: everything but the unpacking is ``real``'s (``exllamav3_ext``, or a V100's ``exl3_sm70.Ext``)."""

    def __init__(self, real: Any):
        self.real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def reconstruct_had_batch(self, w: torch.Tensor, first: torch.Tensor, _suh: torch.Tensor, _svh: torch.Tensor, ggml_type: float, _mcg: bool, _mul1: bool) -> None:
        unpack(first, w, int(ggml_type))


def tables(gu: torch.Tensor, down: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """The nine address tables of ``add_experts`` for the places of ``gu`` [places, 2 I, row bytes] and ``down`` [places, H, row bytes] on their card: gate, up, down, three times each (EXL3 has two vectors beside a matrix)."""
    at = torch.arange(int(gu.shape[0]), dtype=torch.int64, device=gu.device)
    gate = at * int(gu.stride(0)) + gu.data_ptr()
    up = gate + int(gu.stride(1)) * (int(gu.shape[1]) // 2)
    return (gate,) * 3 + (up,) * 3 + (at * int(down.stride(0)) + down.data_ptr(),) * 3


_TABLES: Dict[Tuple[Any, ...], Tuple[torch.Tensor, ...]] = {}


def add_experts(real: Any, x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float, counts: Sequence[int], out: torch.Tensor,
                only: Optional[Sequence[int]] = None) -> None:
    """``out[t] += the sum over the lanes of t`` of ``w * expert(x[t])``, as ``exl3_recon.add_experts`` has it: ``ids`` = places of ``gu`` / ``down``, ``counts`` = the live lanes of every one of them, as the host knows them; ``only`` =
    these places alone."""
    key = (gu.data_ptr(), down.data_ptr(), int(gu.shape[0]), int(gu.shape[1]), *gu.stride()[:2], *down.stride()[:2], str(gu.device))      # (other blocks may come to lie where some have been)
    tabs = _TABLES.get(key)
    if tabs is None:
        if len(_TABLES) >= 256:
            _TABLES.pop(next(iter(_TABLES)))
        tabs = _TABLES[key] = tables(gu, down)
    exl3_recon.add_experts(Ext(real), x.to(torch.float16).contiguous(), ids.to(torch.int64), w.to(torch.float16), int(gu.shape[0]), int(gu.shape[1]) // 2, tabs, float(t1), float(t2), True, float(limit), counts, out, only=only)
