# SPDX-License-Identifier: Apache-2.0
"""A prompt's IQ1_S / IQ2_XXS experts on a Tesla V100, unpacked and multiplied in one launch a projection (layers/moe/formhp_csrc/formhp_gguf_fused_sm70.cuh). ``gguf_tiles`` is the same for a 5090 and a 3080.

WHY. The kernels a V100 had for a prompt round the activations to 8 bits: 1 % from the exact result, and a row that comes in 1e-3 beside another goes out 9e-3 beside it (1.7e-3 with fp16). The way over whole matrices in fp16 has the
arithmetic, and moves 142 MB an expert through the card's memory, however few rows he has. Here a lane unpacks its row of the matrix into registers in front of the product.

WHAT IT COMPUTES. Over the lanes with a place in ``ids`` the sum of ``w * down(silu(min(gate x, c)) * clip(up x, -c, c))``: weights and activations in fp16, sums in fp32 to the end, the lane's weight there. MEASURED on a V100
(the 384 experts of a block of DeepSeek-V4.1, UD-IQ1_S): 2 048 rows of six experts 23 ms, 8 192 66, 24 576 192; over whole matrices 123, 162 and 262. 4.3e-4 from the exact result.

The host waits once a call, for the number of rows every expert has (as the ways before it): a launch has a tile for up to 64 of them. Beside the result a call takes :func:`work_bytes`.

RIGHT OR NOT AT ALL. :func:`prepare` holds a card's answer to made-up experts against the exact one at the start; a card that answers otherwise, or has no library, goes on as before, and a line says why.
``FLLIPER_FORMHP_GGUF_FUSED`` = 0 switches it off (read at every call, also in a running server: the start asks the card in any case).

Third-party projects: Basalt v0.10.0 (MIT) -- the idea of its prompts' experts (moe_fused_iq_v2.cuh: int8, no V100, not IQ1_S); llama.cpp (MIT) -- formats and grids."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.kernel_impl import exl3_recon
from flliper.srt.expfmt.kernel_impl import gguf_routed as gr

logger = logging.getLogger(__name__)
MARK, ENV = "GGUF-FUSED", "FLLIPER_FORMHP_GGUF_FUSED"
#: a library that is built already
ENV_SO = "FLLIPER_GGUF_FUSED_SM70_SO"
SOURCES = ("formhp_gguf_fused_sm70.cu", "formhp_gguf_fused_sm70.cuh", gr.SOURCES[-1])
#: rows between the two products, and experts, of one pair of launches at the most
ROWS, GROUP = 4096, 128
#: what an answer to made-up experts may be from the exact one: 8-bit activations (1e-2) would not pass
APART = 3e-3

_LIB: Dict[str, Any] = {}                                        # "sm70" / "sim" -> the library, None = it cannot be had
_CHECKED: Dict[Tuple[int, int, int], bool] = {}                  # (card, t1, t2) -> its answers are the exact ones
_SAID: set = set()
_LOCK = threading.RLock()
_OWN = threading.local()                                         # a thread's counters of rows, one a card


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("x", "row", "weight", "tile", "first", "second", "out")), *((n, ctypes.c_int32) for n in ("tiles", "into", "width", "type")), ("limit", ctypes.c_float)]


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _without(why: str) -> None:
    if why not in _SAID:
        _SAID.add(why)
        logger.warning("%s NOT IN USE: %s. A prompt's experts go through the kernels with 8-bit activations", MARK, why)


def build(log: Any = None) -> str:
    """The library's path; built by the V100's own compiler if this version of the sources has none yet."""
    from flliper.srt.layers.moe import formhp_v100_launch as VL

    return VL._build_so(os.path.join(gr.CSRC, SOURCES[0]), [os.path.join(gr.CSRC, n) for n in SOURCES[1:]], "libformhp_gguf_fused_sm70", ENV_SO, "a prompt's GGUF experts", log)


def build_sim() -> str:
    """The same file over a host simulation of the card's threads (g++, once a version of the sources): the tests' only."""
    import hashlib
    import shutil
    import subprocess
    import tempfile

    h = hashlib.sha256()
    for n in ("formhp_gguf_fused_sm70_sim.cpp", "formhp_gguf_routed_sim.cpp", *gr.SOURCES[2:], *SOURCES):
        with open(os.path.join(gr.CSRC, n), "rb") as f:
            h.update(f.read() + b"\0")
    so = os.path.join(os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or tempfile.gettempdir(), f"libformhp_gguf_fused_sm70_sim_{h.hexdigest()[:16]}.so")
    if not os.path.exists(so):
        cxx = os.environ.get("CXX") or shutil.which("g++")
        if cxx is None:
            raise RuntimeError("no g++ for the host simulation")
        r = subprocess.run([cxx, "-std=c++17", "-O2", "-w", "-fPIC", "-shared", os.path.join(gr.CSRC, "formhp_gguf_fused_sm70_sim.cpp"), "-o", f"{so}.{os.getpid()}"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-3000:])
        os.replace(f"{so}.{os.getpid()}", so)
    return so


def load(kind: str) -> Any:
    """The library (kept; ``sm70``, or ``sim`` for the tests), or None: said why."""
    with _LOCK:
        if kind not in _LIB:
            try:
                lib = ctypes.CDLL(build(logger.info) if kind == "sm70" else build_sim())
                if lib.formhp_gguf_fused_abi() != ctypes.sizeof(Args):
                    raise RuntimeError(f"ABI drift: library {lib.formhp_gguf_fused_abi()} bytes, python {ctypes.sizeof(Args)}")
                lib.formhp_gguf_fused_run.argtypes, lib.formhp_gguf_fused_run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
                _LIB[kind] = lib
            except Exception as e:  # noqa: BLE001 -- said, and the way that was there before goes on
                _LIB[kind] = None
                _without(f"its library cannot be had ({type(e).__name__}: {str(e).strip()[:600]})")
        return _LIB[kind]


def work_bytes(rows: int, top_k: int, hidden: int = gr.HIDDEN, inter: int = gr.INTER) -> int:
    """Bytes a call takes beside its result, for whoever books it: the rows in fp16, what lies between the two products, and the lanes in the order of their experts (the sort's own copies too)."""
    n = int(rows) * int(top_k)
    return int(rows) * hidden * 2 + min(n, ROWS) * inter * 2 + 72 * n + (1 << 20)


def tables(gu: torch.Tensor, down: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where gate, up and down of every place of ``gu`` [places, 2 I, row bytes] (gate rows, then up) and ``down`` [places, H, row bytes] begin: int64 on their card. They are kept as long as the blocks lie where they lie."""
    at = torch.arange(int(gu.shape[0]), dtype=torch.int64, device=gu.device)
    gate = at * int(gu.stride(0)) + gu.data_ptr()
    return gate, gate + int(gu.stride(1)) * (int(gu.shape[1]) // 2), at * int(down.stride(0)) + down.data_ptr()


def _launch(lib: Any, x: torch.Tensor, tok: torch.Tensor, w: Optional[torch.Tensor], tile: torch.Tensor, first: torch.Tensor, second: Optional[torch.Tensor], out: torch.Tensor, tiles: int, into: int, width: int, t: int,
            limit: float) -> None:
    a = Args(x.data_ptr(), tok.data_ptr(), None if w is None else w.data_ptr(), tile.data_ptr(), first.data_ptr(), None if second is None else second.data_ptr(), out.data_ptr(), tiles, into, width, int(t), float(limit))
    if x.is_cuda:
        with torch.cuda.device(x.device):
            code = lib.formhp_gguf_fused_run(ctypes.byref(a), gr._stream(x.device))
    else:
        code = lib.formhp_gguf_fused_run(ctypes.byref(a), None)
    if code:
        raise RuntimeError(f"{MARK}: the launch failed ({'arguments it does not take' if code == -1 else f'CUDA error {code}'})")


def groups_of(lib: Any, x: torch.Tensor, tok: torch.Tensor, w: torch.Tensor, first: Sequence[torch.Tensor], groups: Sequence[Sequence[Tuple[int, int, int, int]]], types: Tuple[int, int], limit: float, middle: torch.Tensor,
              out: torch.Tensor) -> None:
    """Two launches a group. ``x`` fp16 [T, H]; ``tok`` int64 / ``w`` fp32: the row and the weight of every lane, those of an expert together; ``first``: :func:`tables`, or some of their entries; ``groups``: [(an entry of ``first``,
    the first lane, how many)] each, with no more lanes than ``middle`` fp16 [rows, I] has rows; ``out`` fp32 [T, H], added to."""
    if x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError(f"{MARK}: rows in fp16 in one piece are asked for, not {x.dtype}")
    h, inter, rows = int(x.shape[1]), int(middle.shape[1]), int(lib.formhp_gguf_fused_rows())
    tiles: List[Tuple[int, int, int, int]] = []
    spans = []
    for g in groups:
        begin, place = len(tiles), 0
        for at, lane, n in g:
            tiles += [(at, lane + o, min(rows, n - o), place + o) for o in range(0, n, rows)]
            place += n
        spans.append((begin, len(tiles) - begin))
    tile = torch.tensor(tiles, dtype=torch.int32).to(x.device, non_blocking=True)
    gate, up, down = first
    for begin, n in spans:
        _launch(lib, x, tok, None, tile[begin:], gate, up, middle, n, h, inter, types[0], limit)
        _launch(lib, middle, tok, w, tile[begin:], down, None, out, n, inter, h, types[1], 0.0)


def _counts(device: torch.device, places: int) -> exl3_recon.RowCounts:
    """One for all layers, from the start's question on: its word in page-locked memory is not made beside a prompt."""
    mine = _OWN.__dict__.setdefault("counts", {})
    if str(device) not in mine or mine[str(device)].experts < places:
        mine[str(device)] = exl3_recon.RowCounts(device, max(places, 1024))
    return mine[str(device)]


def run(x: torch.Tensor, first: Sequence[torch.Tensor], inter: int, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float, out: torch.Tensor, lib: Any = None) -> torch.Tensor:
    """``out`` fp32 [T, H], contiguous, has the lanes of ``ids`` [T, K] (places of ``first``, :func:`tables`; anything else = not here) added to it. The host waits for the number of lanes a place has."""
    T, places, k = int(x.shape[0]), int(first[0].numel()), int(ids.shape[1])
    if out.dtype != torch.float32 or tuple(out.shape) != tuple(x.shape) or not out.is_contiguous():
        raise ValueError(f"{MARK}: the sums of {tuple(x.shape)} cannot go into {out.dtype} {tuple(out.shape)}")
    lib = load("sm70") if lib is None else lib
    at, w = ids.reshape(-1).to(torch.int64), w.reshape(-1).to(torch.float32)
    at = torch.where((at >= 0) & (at < places) & (w.to(torch.float16) != 0), at, torch.full_like(at, places))
    counter = _counts(x.device, places + 1)
    counter.take(at, w)                                          # (copied down in front of the sort, so the host builds the tiles beside it)
    order = exl3_recon.short_keys(at, places).argsort(stable=True)
    tok, w, x = order // k, w[order], x.to(torch.float16).contiguous()
    counts, start = counter.get()[:places], [0]
    for n in counts:
        start.append(start[-1] + n)
    if not start[-1]:
        return out
    sorted_lanes(x, tok, w, first, inter, t1, t2, [(e, start[e], n) for e, n in enumerate(counts) if n], limit, out, lib)
    return out


def sorted_lanes(x: torch.Tensor, tok: torch.Tensor, w: torch.Tensor, first: Sequence[torch.Tensor], inter: int, t1: int, t2: int, experts: Sequence[Tuple[int, int, int]], limit: float, out: torch.Tensor, lib: Any = None) -> None:
    """The same for a caller who has the lanes in the order of their experts and knows how many each has: nobody waits, nothing is sorted. ``x`` fp16; ``experts``: [(place, his first lane, how many)]."""
    lib = load("sm70") if lib is None else lib
    groups = [[(experts[i][0], experts[i][1] + o, n) for i, o, n in g] for g in exl3_recon.plan([n for *_e, n in experts], GROUP, min(ROWS, sum(n for *_e, n in experts)))]
    middle = torch.empty((max(sum(n for *_e, n in g) for g in groups), int(inter)), dtype=torch.float16, device=x.device)
    groups_of(lib, x, tok, w, first, groups, (int(t1), int(t2)), float(limit), middle, out)


def ready(device: torch.device, t1: int, t2: int) -> bool:
    """Has this card shown these launches right for the two types (:func:`prepare`), and are they wanted?"""
    return on() and _CHECKED.get((device.index or 0, int(t1), int(t2)), False)


#: rows of the start's questions: two thirds of them for each of three experts, so that every loop of the kernel has a tile (up to 16, 32, 48 and 64 rows)
ASKED = (gr.CASE_ROWS[0], 58, gr.CASE_ROWS[-1])


def prepare(device: torch.device, t1: int, t2: int, limit: float = 10.0, hidden: int = gr.HIDDEN, inter: int = gr.INTER, kind: str = "sm70") -> bool:
    """At load time, once a card and pair of types: the library, and this card's answer to made-up experts, :data:`ASKED` rows of them (``gguf_routed.case``: every lane without an expert, place 0 full of bytes that are no numbers).
    Switched off, too: a server that is told to use it later has it."""
    if t1 not in gr.TYPES or t2 not in gr.TYPES or (kind == "sm70" and gr.kind_of(device) != "sm70"):
        return False
    if not on() and "off" not in _SAID:
        _SAID.add("off")
        logger.warning("%s off (%s=0): a prompt's experts go through the kernels with 8-bit activations", MARK, ENV)
    key = (device.index or 0, int(t1), int(t2))
    if key not in _CHECKED:
        ok, lib = False, load(kind)
        if lib is not None:
            try:
                made_up, said = gr.case(t1, t2, hidden, inter, limit), []
                for rows in ASKED:
                    # (added to sums that stand there, as a prompt's streamed experts are: whoever writes over them, or adds them twice, is as wrong as one who computes wrongly)
                    far, wrong = gr.distances(lambda x, gu, down, ids, w: run(x, tables(gu, down), inter, t1, t2, ids, w, limit, gr.standing(x, made_up), lib) - gr.standing(x, made_up), device, rows, *made_up)
                    said.append((rows, far, wrong))
                ok = all(far < APART and wrong > 5e-2 for _n, far, wrong in said)
                (logger.info if ok else logger.error)("%s %s on %s, types %d / %d; from the exact result: %s", MARK, "right" if ok else "WRONG", device, t1, t2,
                                                      ", ".join(f"{rows} rows {far:.1e} ({wrong:.1e} with two experts exchanged)" for rows, far, wrong in said))
                if not ok:
                    _without(f"its answers to made-up experts are wrong on {device}")
            except Exception as e:  # noqa: BLE001 -- a start does not end for a faster kernel
                logger.error("%s FAILED on %s at its first launch: %s: %s", MARK, device, type(e).__name__, str(e).strip()[:600])
                _without(f"its first launch on {device} failed ({type(e).__name__})")
        _CHECKED[key] = ok
    return _CHECKED[key]
