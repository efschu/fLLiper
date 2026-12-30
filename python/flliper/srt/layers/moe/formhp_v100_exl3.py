# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_exl3 -- the EXL3 expert kernels of the Tesla V100 (sm_70) as a library: build, ctypes, one layer call (formhp-exl3-1121).


The kernels are ``formhp_csrc/formhp_v100_exl3_kernels.cuh`` (1Cat-vLLM's exl3_moe_sm70 bodies, Apache-2.0, with the mul1 codebook, Form B's
local-expert mask, the arena's row fields and the checkpoint's own tile order -- the header names every change). This module is what the
V100's expert library calls:

  * :func:`build` -- ``libformhp_v100_exl3_sm70_<hash>.so`` through the SAME nvcc command, cache and lock as the V100's other kernel
    libraries (``formhp_v100_launch._build_so``; ``FLLIPER_V100_EXL3_SO`` names a prebuilt one);
  * :class:`Exl3Lib` -- the five entry points on the card (torch's current stream: a recorded start lands on the capture stream; no sync,
    no allocation);
  * :class:`Exl3Work` -- the work buffers of ``T`` rows (fixed per T, so a (layer, T) call can be recorded);
  * :func:`layer_call` -- ONE layer: pre, gemv (gate + up), mid, gemv (down), post = FIVE kernel starts, whatever T is.

``Exl3SimLib`` runs the SAME kernel source on the host (``formhp_csrc/formhp_v100_exl3_sim.cpp``, g++) with the same methods, so the CPU
tests drive this module's own sequencing and pointer arithmetic against the numpy codec.

The arena of one layer is the six row fields of the expert format ``exl3`` (``expfmt/kernel_impl/exl3_arena``), each a contiguous tensor
with one slot per local expert: ``w13`` int16 [n, 2, H/16, I/16, 16 K] (gate, up), ``w2`` int16 [n, I/16, H/16, 16 K], ``su13`` fp16
[n, 2, H], ``sv13`` fp16 [n, 2, I], ``su2`` fp16 [n, I], ``sv2`` fp16 [n, H] -- the checkpoint's bytes, the same on every card.

ctypes + stdlib + torch. Fremdprojekte: 1Cat-vLLM (Apache-2.0) kernel bodies; ExLlamaV3 (MIT) the format and the mul1 definition.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch

MARK = "FORMHP-V100-EXL3"
ENV_SO = "FLLIPER_V100_EXL3_SO"   # a prebuilt library instead of the nvcc build (deployment path, not a mode switch)
_CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
SRC = os.path.join(_CSRC, "formhp_v100_exl3.cu")
DEPS = (os.path.join(_CSRC, "formhp_v100_exl3_kernels.cuh"), os.path.join(_CSRC, "formhp_v100_exl3_fat.cuh"))
SIM_SRC = os.path.join(_CSRC, "formhp_v100_exl3_sim.cpp")
SIM_DEPS = DEPS + (os.path.join(_CSRC, "formhp_host_sim.h"), os.path.join(_CSRC, "formhp_door_common.h"))
#: kernel starts of one layer call (pre, gemv gate + up, mid, gemv down, post) -- independent of T
STARTS = 5
ABI = 6
#: slots of ONE expert that one block of the grouped gemv multiplies (the 8 rows of mma.m8n8k4)
RUN_ROWS = 8
#: v100-1224: ... and of the kernel that decodes the expert once for up to so many (formhp_v100_exl3_fat.cuh)
FAT_ROWS = (32, 64)
ENV_RUN_ROWS = "FLLIPER_FORMHP_V100_RUN_ROWS"
#: by the rows a run: how many blocks of that kernel an SM of the V100 is meant to hold at once, and the 32-bit registers a thread may take for it (65 536 an SM, 128 threads a block, given out in
#: eights). test_v100_exl3_fat_1224 holds the compiler's own count against it.
FAT_BLOCKS = {32: 3, 64: 2}
FAT_REGS = {r: min(255, 65536 // (128 * n) // 8 * 8) for r, n in FAT_BLOCKS.items()}
#: the bit rates the gemv is built for (the 64-bit window of four positions holds K <= 5) and ExLlamaV3's codebook ids the kernels decode
BITS = (1.5, 2, 2.5, 3, 3.5, 4, 5)
CODEBOOK_IDS = {"mcg": 1, "mul1": 2}
FIELDS = ("w13", "w2", "su13", "sv13", "su2", "sv2")
#: blockIdx.y carries the slot: the fused gate + up launch needs 2 * T * top_k <= 65535
MAX_GRID_Y = 65535


class Exl3KernelError(RuntimeError):
    """A call the kernels do not compute (shape, bit rate, codebook) or a CUDA error of a launch -- named."""


def build(log: Optional[Callable[[str], None]] = None) -> str:
    """Path of ``libformhp_v100_exl3_sm70_<hash>.so`` (nvcc once per source hash, the hash covers the .cu and the kernel header)."""
    from flliper.srt.layers.moe import formhp_v100_launch as LM

    return LM._build_so(SRC, DEPS, "libformhp_v100_exl3_sm70", ENV_SO, "the EXL3 expert kernels", log)


def build_sim() -> str:
    """The host simulation library (g++, once per source hash, in the temp directory) -- tests and CPU checks only."""
    h = hashlib.sha256()
    for p in (SIM_SRC,) + SIM_DEPS:
        with open(p, "rb") as f:
            h.update(f.read() + b"\0")
    so = os.path.join(tempfile.gettempdir(), f"fl_v100x_sim_{h.hexdigest()[:16]}.so")
    if not os.path.exists(so):
        cxx = os.environ.get("CXX") or shutil.which("g++")
        if cxx is None:
            raise Exl3KernelError("g++ not found: the EXL3 kernel simulation cannot be built")
        tmp = so + f".tmp{os.getpid()}"
        cmd = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-mf16c", "-pthread", "-fPIC", "-shared",
               "-x", "c++", SIM_SRC, "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=_CSRC)
        if r.returncode:
            raise Exl3KernelError(f"g++ failed ({r.returncode}): {r.stderr[-2000:]}")
        os.replace(tmp, so)
    return so


def _ptr(t: torch.Tensor) -> int:
    return int(t.data_ptr())


def half_bits(rate) -> int:
    """The kernels' rate word: bits an element in halves (2.5 -> 5)."""
    kh = int(round(2.0 * float(rate)))
    if kh != 2.0 * float(rate):
        raise Exl3KernelError(f"EXL3 bit rate {rate!r}: no multiple of a half bit")
    return kh


class _Calls:
    """The five entry points, device or simulation: the argument lists differ only in the trailing stream."""

    lib: Any
    prefix: str
    sim: bool

    def _bind(self) -> None:
        vp, ci, cll = C.c_void_p, C.c_int, C.c_longlong
        tail = [] if self.sim else [vp]
        L, p = self.lib, self.prefix
        getattr(L, p + "abi").restype = ci
        for name, args in (("pre", [vp, vp, vp, ci, vp, vp, vp, ci, ci, ci, ci]),
                           ("gemv", [vp, cll, cll, vp, vp, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci]),
                           ("gemv_runs", [vp, cll, cll, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci]),
                           ("gemv_fat", [vp, cll, cll, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci]),
                           ("mid", [vp, vp, vp, vp, ci, vp, vp, vp, ci, ci, C.c_float]),
                           ("mid1", [vp, vp, vp, ci, vp, vp, vp, ci, ci, C.c_float]),
                           ("post", [vp, vp, vp, ci, vp, vp, vp, ci, ci, ci]),
                           ("zc_split", [vp, ci, ci, ci, ci, ci, vp, vp, vp, ci, vp, vp, vp]),
                           ("zc_stage", [vp, cll, vp, vp, vp, vp, ci])):
            fn = getattr(L, p + name)
            fn.restype = ci
            fn.argtypes = args + tail
        dp = getattr(L, p + "devptr")
        dp.restype, dp.argtypes = C.c_ulonglong, [vp]

    def _tail(self, dev) -> tuple:
        return () if self.sim else (int(torch.cuda.current_stream(dev).cuda_stream),)

    def _chk(self, what: str, r: int) -> None:
        if r:
            raise Exl3KernelError(f"{self.prefix}{what}: " + ("the simulation refused the call" if self.sim else f"CUDA error {r}"))

    def pre(self, h_bf16, ids, g2l_row, n_experts: int, su13, xg, xu, hidden: int, tokens: int, topk: int, shards: int = 2) -> None:
        self._chk("pre", getattr(self.lib, self.prefix + "pre")(_ptr(h_bf16), _ptr(ids), _ptr(g2l_row), int(n_experts), _ptr(su13), _ptr(xg), None if xu is None else _ptr(xu),
                                                             int(hidden), int(tokens), int(topk), int(shards), *self._tail(h_bf16.device)))

    def gemv(self, trellis, slot_words: int, off2_words: int, ids, g2l_row, n_experts: int, x, y, x2, y2, k: int, n: int, bits: int, codebook: int,
             slots: int) -> None:
        self._chk("gemv", getattr(self.lib, self.prefix + "gemv")(
            _ptr(trellis), int(slot_words), int(off2_words), _ptr(ids), _ptr(g2l_row), int(n_experts), _ptr(x), _ptr(y),
            None if x2 is None else _ptr(x2), None if y2 is None else _ptr(y2), int(k), int(n), half_bits(bits), int(codebook), int(slots),
            *self._tail(x.device)))

    def gemv_runs(self, trellis, slot_words: int, off2_words: int, runs, run_loc, x, y, x2, y2, k: int, n: int, bits: int, codebook: int,
                  n_runs: int) -> None:
        """The gemv over RUNS of up to 8 slots of one expert (``build_runs``): the grid is ``n_runs`` (twice for the fused gate + up launch)."""
        self._chk("gemv_runs", getattr(self.lib, self.prefix + "gemv_runs")(
            _ptr(trellis), int(slot_words), int(off2_words), _ptr(runs), _ptr(run_loc), _ptr(x), _ptr(y),
            None if x2 is None else _ptr(x2), None if y2 is None else _ptr(y2), int(k), int(n), half_bits(bits), int(codebook), int(n_runs),
            *self._tail(x.device)))

    def gemv_fat(self, trellis, slot_words: int, off2_words: int, runs, run_loc, x, y, x2, y2, k: int, n: int, bits: int, codebook: int, n_runs: int, rows: int) -> None:
        """The same over runs of up to ``rows`` = 32 or 64 slots: the expert is decoded once a run, not once every eight rows (formhp_v100_exl3_fat.cuh)."""
        self._chk("gemv_fat", getattr(self.lib, self.prefix + "gemv_fat")(
            _ptr(trellis), int(slot_words), int(off2_words), _ptr(runs), _ptr(run_loc), _ptr(x), _ptr(y),
            None if x2 is None else _ptr(x2), None if y2 is None else _ptr(y2), int(k), int(n), half_bits(bits), int(codebook), int(n_runs), int(rows),
            *self._tail(x.device)))

    def mid(self, yg, yu, ids, g2l_row, n_experts: int, sv13, su2, hm, inter: int, slots: int, clamp: float = 0.0) -> None:
        """The middle of a gated expert; ``clamp`` > 0 = the activation limit (gate from above, up on both sides)."""
        self._chk("mid", getattr(self.lib, self.prefix + "mid")(_ptr(yg), _ptr(yu), _ptr(ids), _ptr(g2l_row), int(n_experts), _ptr(sv13), _ptr(su2),
                                                             _ptr(hm), int(inter), int(slots), float(clamp), *self._tail(yg.device)))

    def mid1(self, yu, ids, g2l_row, n_experts: int, sv13, su2, hm, inter: int, slots: int, clamp: float) -> None:
        """The middle of a one-matrix expert: ``hm = had128((c tanh(relu(u) / c))^2 * suh_d)``."""
        self._chk("mid1", getattr(self.lib, self.prefix + "mid1")(_ptr(yu), _ptr(ids), _ptr(g2l_row), int(n_experts), _ptr(sv13), _ptr(su2), _ptr(hm),
                                                               int(inter), int(slots), float(clamp), *self._tail(yu.device)))

    def post(self, yd, ids, g2l_row, n_experts: int, topk_w, sv2, out, hidden: int, tokens: int, topk: int) -> None:
        self._chk("post", getattr(self.lib, self.prefix + "post")(_ptr(yd), _ptr(ids), _ptr(g2l_row), int(n_experts), _ptr(topk_w), _ptr(sv2), _ptr(out),
                                                               int(hidden), int(tokens), int(topk), *self._tail(yd.device)))


    def devptr(self, host: int) -> int:
        """The card's address of a page-locked, mapped host address (0 = not mapped)."""
        return int(getattr(self.lib, self.prefix + "devptr")(int(host)))

    def zc_split(self, cpu_slots, n_tab: int, layer: int, n_layers: int, me: int, ring: int, round_dev, owner_tabs: int, z: int, ids, item_row, meta) -> None:
        self._chk("zc_split", getattr(self.lib, self.prefix + "zc_split")(
            _ptr(cpu_slots), int(cpu_slots.numel()), int(n_tab), int(layer), int(n_layers), int(me), int(ring), _ptr(round_dev), int(owner_tabs), int(z),
            _ptr(ids), _ptr(item_row), _ptr(meta), *self._tail(ids.device)))

    def zc_stage(self, src: int, pitch: int, off, dst, item_row, z: int) -> None:
        """``off`` / ``dst`` = per field (byte offset in a row) / (the contiguous [z, ...] tensor)."""
        a6 = C.c_longlong * 6
        nb = a6(*(int(t[0].numel()) * int(t.element_size()) for t in dst))
        self._chk("zc_stage", getattr(self.lib, self.prefix + "zc_stage")(
            int(src), int(pitch), a6(*(int(o) for o in off)), nb, a6(*(_ptr(t) for t in dst)), _ptr(item_row), int(z), *self._tail(item_row.device)))


class Exl3Lib(_Calls):
    """``formhp_v100_exl3.cu`` on the card (ABI 6: rates in half bits, ``mid`` with the activation limit)."""

    prefix, sim = "formhp_v100_exl3_", False

    def __init__(self, so: str):
        self.so = so
        self.lib = C.CDLL(so)
        self._bind()
        if self.lib.formhp_v100_exl3_abi() != ABI:
            raise Exl3KernelError(f"{so}: EXL3 kernel ABI {self.lib.formhp_v100_exl3_abi()} != {ABI}")


class Exl3SimLib(_Calls):
    """The same kernels on the host (plain pointers of CPU tensors)."""

    prefix, sim = "formhp_v100x_sim_", True

    def __init__(self, so: Optional[str] = None):
        self.so = so or build_sim()
        self.lib = C.CDLL(self.so)
        self._bind()
        self.lib.formhp_v100x_sim_codes.restype = C.c_int
        self.lib.formhp_v100x_sim_codes.argtypes = [C.c_int, C.c_void_p]

    def codes(self, codebook: str) -> torch.Tensor:
        """fp16 [65536]: the value the KERNEL decodes for every state (the codec's table, bit for bit -- a test pins it)."""
        out = torch.zeros(65536, dtype=torch.int16)
        if self.lib.formhp_v100x_sim_codes(int(CODEBOOK_IDS[codebook]), _ptr(out)) != 0:
            raise Exl3KernelError(f"the simulation has no codebook {codebook!r}")
        return out.view(torch.float16)


def open_lib(log: Optional[Callable[[str], None]] = None) -> Exl3Lib:
    return Exl3Lib(build(log))


def run_rows() -> int:
    """``FLLIPER_FORMHP_V100_RUN_ROWS``: the rows one decoding of an expert's weights serves in a prompt's window -- 8 = the kernel until now, 32 or 64 = :data:`FAT_ROWS`. Read at every window (the switch
    file turns it while the server runs); anything else is 8."""
    try:
        v = int(str(os.environ.get(ENV_RUN_ROWS, "") or RUN_ROWS).strip())
    except ValueError:
        return RUN_ROWS
    return v if v in FAT_ROWS else RUN_ROWS


def run_cap(slots: int, n_local: int, rows: int = RUN_ROWS) -> int:
    """The most runs ``slots`` slots over ``n_local`` local experts can make: an expert's c slots are ceil(c / rows) runs, so the sum is at most
    floor(slots / rows) full runs plus one partial run per expert (never 0: the grid has a row)."""
    return max(1, int(slots) // int(rows) + int(n_local))


def table_entries(slots: int, n_local: int) -> int:
    """Entries of the run table that holds the runs of either kernel, with one run more: the sink where another tier's lanes are scattered (never read by a kernel)."""
    return max((run_cap(slots, n_local, r) + 1) * r for r in (RUN_ROWS,) + FAT_ROWS)


def step_layout(slots: int, hidden: int, inter: int, shards: int = 2) -> Tuple[int, Dict[str, int]]:
    """(bytes, {buffer: its first byte}) of the one piece that the buffers between the starts of a layer call lie in, for ``slots`` slots.

    A buffer is written by one start and read by the next one alone: ``pre`` writes x (xg, xu), the first gemv reads it and writes y (yg, yu), ``mid`` reads y and writes hm, the second gemv reads hm and writes yd, ``post``
    reads yd. So only two of them hold something at a time, x and y, y and hm, hm and yd: y lies at the end of the piece, x and hm begin at its front, yd follows hm. The starts of a call go to one stream and run one after
    the other there. Another call's ``pre`` finds nobody at work either: the same window's next rows go to the same stream, and the request of another window comes when the answer of the one before is there, which leaves
    behind its ``post``. (Not with FLLIPER_FORMHP_PREFILL_FIRST=0, a lane each for prompts and decode rounds: a prompt's window of few rows and a round would meet on the decode's work area. They would have met there before,
    too, on y and on the result: whoever wants both lanes gives each a work area.)"""
    s, h, i, m = int(slots), int(hidden), int(inter), int(shards)
    x, y, hm, yd = s * h * 2 * m, s * i * 4 * m, s * i * 2, s * h * 4
    size = max(x + y, y + hm, hm + yd)
    at = {"xg": 0, "yg": size - y, "hm": 0, "yd": hm}
    if m == 2:
        at.update(xu=s * h * 2, yu=size - y + s * i * 4)
    return size, at


def work_bytes(tokens: int, topk: int, hidden: int, inter: int, runs_for: int = 0, shards: int = 2) -> int:
    """Bytes of the work buffers of one ``Exl3Work`` (the VRAM plan's term), all that it keeps; ``runs_for`` > 0 = with the run tables for that many local experts. Not in it: what
    a grouped call holds while it sorts its slots (:func:`build_runs`), and the caller's sums."""
    s = int(tokens) * int(topk)
    b = step_layout(s, hidden, inter, shards)[0] + int(tokens) * int(hidden) * 4
    if int(runs_for) > 0:
        b += table_entries(s, runs_for) * 4 + (run_cap(s, runs_for) + 1) * 4 + 2 * s * 8
    return b


class Exl3Work:
    """The buffers of a layer call of ``T`` rows at top-``k``: rotated inputs (gate, up), the two fp32 gemv outputs, the rotated activation, the
    down gemv output and the result. Allocated once; a masked slot's rows are never read (the kernels skip it), so nothing is cleared between calls. What one start hands to the next lies in one piece, where a buffer
    takes the room of those that are read already (:func:`step_layout`); the result has a room of its own, it is read behind the call."""

    def __init__(self, tokens: int, topk: int, hidden: int, inter: int, device, runs_for: int = 0, shards: int = 2):
        """``runs_for`` > 0: also the run tables of the grouped gemv (``layer_call_runs``) for up to that many local experts of a layer."""
        s = int(tokens) * int(topk)
        if int(tokens) < 1 or int(topk) < 1 or int(shards) * s > MAX_GRID_Y:
            raise Exl3KernelError(f"Exl3Work: T={tokens} x top-{topk}: the first gemv launch carries the slot in blockIdx.y ({int(shards)} * slots <= {MAX_GRID_Y})")
        self.T, self.topk, self.H, self.I = int(tokens), int(topk), int(hidden), int(inter)
        z = lambda *shape, dtype: torch.zeros(shape, dtype=dtype, device=device)   # noqa: E731
        self.shards = int(shards)          # matrices of the first GEMM: 2 = gate, up; 1 = one matrix (xg / yg hold it, no second pair of buffers)
        two = self.shards == 2
        size, at = step_layout(s, hidden, inter, self.shards)
        self.steps = z(size, dtype=torch.uint8)
        part = lambda name, width, dtype: self.steps[at[name]: at[name] + s * int(width) * torch.empty(0, dtype=dtype).element_size()].view(dtype).view(s, int(width))   # noqa: E731
        self.xg, self.xu = part("xg", hidden, torch.float16), part("xu", hidden, torch.float16) if two else None
        self.yg, self.yu = part("yg", inter, torch.float32), part("yu", inter, torch.float32) if two else None
        self.hm = part("hm", inter, torch.float16)
        self.yd = part("yd", hidden, torch.float32)
        self.out = z(tokens, hidden, dtype=torch.float32)
        self.runs_for = int(runs_for)
        self.runs = self.run_loc = None
        if self.runs_for > 0:
            self.runs = torch.full((table_entries(s, self.runs_for),), -1, dtype=torch.int32, device=device)
            self.run_loc = torch.full((run_cap(s, self.runs_for) + 1,), -1, dtype=torch.int32, device=device)      # (+ one sink entry; the most runs are those of 8 rows)
            self._arange = torch.arange(s, dtype=torch.int64, device=device)
            self._ones = torch.ones(s, dtype=torch.int64, device=device)

    @property
    def nbytes(self) -> int:
        ts = [self.steps, self.out] + ([self.runs, self.run_loc, self._arange, self._ones] if self.runs is not None else [])
        return int(sum(t.numel() * t.element_size() for t in ts))


def check_fields(fields: Mapping[str, torch.Tensor], hidden: int, inter: int) -> Dict[str, int]:
    """The geometry of one layer's row fields, checked once (at load / before a capture, never inside a round): -> ``{slots, k13, k2}``. A field that
    is not what the kernels walk (dtype, shape, contiguity, bit rate) is refused by name."""
    h, i = int(hidden), int(inter)
    if h % 128 or i % 128 or (h // 16) % 4 or (i // 16) % 4:
        raise Exl3KernelError(f"EXL3 experts {h} -> {i}: both widths must be multiples of 128 (Hadamard blocks; the gemv walks k in 4 warps of 16-row tiles)")
    missing = [f for f in FIELDS if f not in fields]
    if missing:
        raise Exl3KernelError(f"EXL3 layer fields: missing {missing}")
    w13, w2 = fields["w13"], fields["w2"]
    n = int(w13.shape[0])
    if w13.dim() != 5 or int(w13.shape[-1]) % 8 or w2.dim() != 4 or int(w2.shape[-1]) % 8:
        raise Exl3KernelError(f"EXL3 layer fields: trellis shapes {tuple(w13.shape)} / {tuple(w2.shape)} (a tile holds 16 K int16, K in half steps)")
    (k13, k2), g = ((n16 // 16 if n16 % 16 == 0 else n16 / 16.0) for n16 in (int(w13.shape[-1]), int(w2.shape[-1]))), int(w13.shape[1])
    if g not in (1, 2):
        raise Exl3KernelError(f"EXL3 layer fields: {g} matrices in the first GEMM (2 = gate, up; 1 = a one-matrix expert)")
    want = {"w13": ((n, g, h // 16, i // 16, int(16 * k13)), torch.int16), "w2": ((n, i // 16, h // 16, int(16 * k2)), torch.int16),
            "su13": ((n, g, h), torch.float16), "sv13": ((n, g, i), torch.float16), "su2": ((n, i), torch.float16), "sv2": ((n, h), torch.float16)}
    for f, (shape, dtype) in want.items():
        t = fields[f]
        if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
            raise Exl3KernelError(f"EXL3 layer field {f}: {t.dtype} {tuple(t.shape)}{'' if t.is_contiguous() else ' (not contiguous)'}, the kernels walk "
                                  f"{dtype} {shape} contiguous")
    if k13 not in BITS or k2 not in BITS:
        raise Exl3KernelError(f"EXL3 bit rates K {k13} / {k2}: the sm_70 gemv is built for K in {BITS}")
    return {"slots": n, "k13": k13, "k2": k2, "shards": g}


def _clamp_of(shards: int, clamp: Optional[float]) -> float:
    """The activation clamp of a layer call: the caller's, else the boot's expert kind (a gated layer may have none = 0; a one-matrix layer must have one)."""
    if clamp is None:
        from flliper.srt.expfmt.entry import current_kind

        clamp = float(current_kind().clamp)
    if int(shards) == 2:
        if not float(clamp) >= 0.0:
            raise Exl3KernelError(f"EXL3 activation limit {clamp!r}")
        return float(clamp)
    if not float(clamp) > 0.0:
        raise Exl3KernelError("a one-matrix EXL3 layer needs the activation clamp (the boot's expert kind has none)")
    return float(clamp)


def _two(work: "Exl3Work", shards: int) -> bool:
    if int(shards) != work.shards:
        raise Exl3KernelError(f"EXL3 layer call: the layer has {int(shards)} matrices in the first GEMM, the work area was made for {work.shards}")
    return int(shards) == 2


def layer_call(lib: _Calls, work: Exl3Work, fields: Mapping[str, torch.Tensor], g2l_row: torch.Tensor, h_bf16: torch.Tensor, ids: torch.Tensor,
               weights: torch.Tensor, codebook: str, geom: Optional[Dict[str, int]] = None, clamp: Optional[float] = None) -> torch.Tensor:
    """ONE layer's routed experts of this card: ``h_bf16`` bf16 [T, H], ``ids`` int32 [T, k] GLOBAL expert ids, ``weights`` fp32 [T, k], ``g2l_row``
    int32 [E] (local slot or -1) -> the first T rows of ``work.out`` fp32 (the caller copies them out). An expert that is not local adds exactly
    0. T may be smaller than the work area (the tail of a chunked prefill). ``geom`` = :func:`check_fields` of these fields (pass it from the load:
    the checks then cost nothing per call). Five starts, no host sync."""
    g = geom if geom is not None else check_fields(fields, work.H, work.I)
    T, k = int(ids.shape[0]), int(ids.shape[1])
    if not 1 <= T <= work.T or k != work.topk or tuple(h_bf16.shape) != (T, work.H) or tuple(weights.shape) != (T, k):
        raise Exl3KernelError(f"EXL3 layer call: rows {tuple(h_bf16.shape)}, ids {tuple(ids.shape)}, weights {tuple(weights.shape)} against a work area of "
                              f"T={work.T} top-{work.topk} H={work.H}")
    if h_bf16.dtype != torch.bfloat16 or ids.dtype != torch.int32 or weights.dtype != torch.float32 or g2l_row.dtype != torch.int32:
        raise Exl3KernelError(f"EXL3 layer call: dtypes {h_bf16.dtype} / {ids.dtype} / {weights.dtype} / g2l {g2l_row.dtype} (bf16, int32, fp32, int32)")
    if codebook not in CODEBOOK_IDS:
        raise Exl3KernelError(f"EXL3 codebook {codebook!r}: the sm_70 kernels decode {sorted(CODEBOOK_IDS)}")
    cb, ne, s = CODEBOOK_IDS[codebook], int(g2l_row.shape[0]), T * k
    w13, w2 = fields["w13"], fields["w2"]
    words13 = int(w13[0].numel()) // 2            # uint32 words from one slot to the next (gate then up)
    sh = int(g.get("shards", 2))
    two, cl = _two(work, sh), _clamp_of(sh, clamp)
    lib.pre(h_bf16, ids, g2l_row, ne, fields["su13"], work.xg, work.xu, work.H, T, k, sh)
    lib.gemv(w13, words13, words13 // 2 if two else 0, ids, g2l_row, ne, work.xg, work.yg, work.xu, work.yu, work.H, work.I, g["k13"], cb, s)
    if two:
        lib.mid(work.yg, work.yu, ids, g2l_row, ne, fields["sv13"], fields["su2"], work.hm, work.I, s, cl)
    else:
        lib.mid1(work.yg, ids, g2l_row, ne, fields["sv13"], fields["su2"], work.hm, work.I, s, cl)
    lib.gemv(w2, int(w2[0].numel()) // 2, 0, ids, g2l_row, ne, work.hm, work.yd, None, None, work.I, work.H, g["k2"], cb, s)
    lib.post(work.yd, ids, g2l_row, ne, weights, fields["sv2"], work.out, work.H, T, k)
    return work.out if T == work.T else work.out[:T]


def build_runs(work: Exl3Work, ids: torch.Tensor, g2l_row: torch.Tensor, n_local: int, rows: int = RUN_ROWS) -> int:
    """The run table of ``ids`` (int32 [T, k] GLOBAL ids) on the card, into ``work.runs`` / ``work.run_loc``: the slots s = t k + j whose expert is
    local, sorted by local expert (stable: a token's order is kept) and cut into runs of ``rows``. ``runs[rows r + j]`` = slot or -1,
    ``run_loc[r]`` = the local expert of run r or -1. -> the grid height R = ``run_cap(T k, n_local)`` (static per T: recordable); runs past the last
    one stay -1 and their blocks leave at once. Fixed shapes, no host sync: a dozen small launches for the whole piece."""
    if work.runs is None:
        raise Exl3KernelError("build_runs: this work area has no run tables (Exl3Work(..., runs_for=))")
    s = int(ids.numel())
    nl, rows = int(n_local), int(rows)
    if rows != RUN_ROWS and rows not in FAT_ROWS:
        raise Exl3KernelError(f"build_runs: runs of {rows} rows (the kernels take {(RUN_ROWS,) + FAT_ROWS})")
    r = run_cap(s, nl, rows)
    if r > int(work.run_loc.numel()) - 1 or (r + 1) * rows > int(work.runs.numel()) or nl < 1 or s > int(work._arange.numel()):
        raise Exl3KernelError(f"build_runs: {s} slots over {nl} local experts need {r} runs, the work area holds {int(work.run_loc.numel()) - 1}")
    flat = ids.reshape(-1).to(torch.int64)
    e = int(g2l_row.numel())
    loc = g2l_row.to(torch.int64).index_select(0, flat.clamp(0, e - 1))
    loc = torch.where((flat >= 0) & (flat < e) & (loc < nl), loc, torch.full_like(loc, -1))
    key = torch.where(loc >= 0, loc, torch.full_like(loc, nl))                    # another tier's lanes sort behind every local expert
    ks, order = torch.sort(key, stable=True)
    ar = work._arange[:s]
    pos = ar - torch.searchsorted(ks, ks)                                         # position inside the expert's lanes
    cnt = torch.zeros(nl + 1, dtype=torch.int64, device=ids.device).scatter_add_(0, ks, work._ones[:s])
    nrun = (cnt + (rows - 1)) // rows
    base = torch.cumsum(nrun, 0) - nrun                                           # the expert's first run
    valid = ks < nl
    rid = base.index_select(0, ks) + pos // rows
    col = pos % rows
    runs, run_loc = work.runs[: (r + 1) * rows], work.run_loc[: r + 1]
    runs.fill_(-1)
    run_loc.fill_(-1)
    runs.scatter_(0, torch.where(valid, rid * rows + col, torch.full_like(rid, r * rows)), order.to(torch.int32))
    run_loc.scatter_(0, torch.where(valid & (col == 0), rid, torch.full_like(rid, r)), ks.to(torch.int32))
    return r


def layer_call_runs(lib: _Calls, work: Exl3Work, fields: Mapping[str, torch.Tensor], g2l_row: torch.Tensor, h_bf16: torch.Tensor, ids: torch.Tensor,
                    weights: torch.Tensor, codebook: str, geom: Optional[Dict[str, int]] = None, clamp: Optional[float] = None, rows: int = RUN_ROWS) -> torch.Tensor:
    """:func:`layer_call` for a prefill piece: the two gemv launches go over RUNS -- an expert's rows are decoded once per run of ``rows`` slots that
    route to it, and the grid is the runs, not every slot (FINDING boot X3A23: the V100 decided a 13 236-token piece, 7.76 s, while both 3080
    waited). The glue launches (pre, mid, post) are the same; the numbers are ``layer_call``'s bit for bit (the rows of an mma are independent)."""
    g = geom if geom is not None else check_fields(fields, work.H, work.I)
    T, k = int(ids.shape[0]), int(ids.shape[1])
    if not 1 <= T <= work.T or k != work.topk or tuple(h_bf16.shape) != (T, work.H) or tuple(weights.shape) != (T, k):
        raise Exl3KernelError(f"EXL3 layer call (runs): rows {tuple(h_bf16.shape)}, ids {tuple(ids.shape)}, weights {tuple(weights.shape)} against a work "
                              f"area of T={work.T} top-{work.topk} H={work.H}")
    if h_bf16.dtype != torch.bfloat16 or ids.dtype != torch.int32 or weights.dtype != torch.float32 or g2l_row.dtype != torch.int32:
        raise Exl3KernelError(f"EXL3 layer call (runs): dtypes {h_bf16.dtype} / {ids.dtype} / {weights.dtype} / g2l {g2l_row.dtype} (bf16, int32, fp32, int32)")
    if codebook not in CODEBOOK_IDS:
        raise Exl3KernelError(f"EXL3 codebook {codebook!r}: the sm_70 kernels decode {sorted(CODEBOOK_IDS)}")
    cb, ne, s = CODEBOOK_IDS[codebook], int(g2l_row.shape[0]), T * k
    w13, w2 = fields["w13"], fields["w2"]
    words13 = int(w13[0].numel()) // 2
    sh = int(g.get("shards", 2))
    two, cl = _two(work, sh), _clamp_of(sh, clamp)
    r = build_runs(work, ids, g2l_row, int(g["slots"]), rows)

    def gemv(trellis, words, off2, x, y, x2, y2, kk, nn, bits):
        if int(rows) == RUN_ROWS:
            lib.gemv_runs(trellis, words, off2, work.runs, work.run_loc, x, y, x2, y2, kk, nn, bits, cb, r)
        else:
            lib.gemv_fat(trellis, words, off2, work.runs, work.run_loc, x, y, x2, y2, kk, nn, bits, cb, r, int(rows))

    lib.pre(h_bf16, ids, g2l_row, ne, fields["su13"], work.xg, work.xu, work.H, T, k, sh)
    gemv(w13, words13, words13 // 2 if two else 0, work.xg, work.yg, work.xu, work.yu, work.H, work.I, g["k13"])
    if two:
        lib.mid(work.yg, work.yu, ids, g2l_row, ne, fields["sv13"], fields["su2"], work.hm, work.I, s, cl)
    else:
        lib.mid1(work.yg, ids, g2l_row, ne, fields["sv13"], fields["su2"], work.hm, work.I, s, cl)
    gemv(w2, int(w2[0].numel()) // 2, 0, work.hm, work.yd, None, None, work.I, work.H, g["k2"])
    lib.post(work.yd, ids, g2l_row, ne, weights, fields["sv2"], work.out, work.H, T, k)
    return work.out if T == work.T else work.out[:T]
