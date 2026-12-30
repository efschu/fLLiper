# SPDX-License-Identifier: Apache-2.0
"""The matrix an Engram block of DeepSeek-V4.1 multiplies its table rows with, in six bits: as the GGUF set beside the checkpoint has it, or made of the checkpoint's own when it is loaded.

WHY. Blocks 1 and 14 multiply a token's 6 144 table values with 25 600 rows (a key for each of the four streams, then the value). In the checkpoint's 16 bits that is 300 MiB a block: a round reads all of it, 193 us a block
whatever the number of tokens, and some 22 launches of torch behind it take 27 more (a trace). The set the routed experts come from (UD-IQ1_S) has the same matrix as Q6_K of llama.cpp: 123 MiB a block, 1.7 % off
the checkpoint's values (relative, over a row; 3.5 % where a whole row is below 1e-3) where the packed attention and shared expert are some 4 % off theirs.

WHAT IT DOES. The set's matrix is loaded in the place of the checkpoint's. A round multiplies in one launch that reads it once for all tokens, and a second one makes the gates and writes the streams
(layers/moe/formhp_csrc/formhp_ds41_small.cuh: ``six``, ``mix``). A prompt's piece has it opened into fp16, a fifth at a time, in the card's one scratch for unpacked weights, and goes through it with all of its tokens
before the next fifth: opened once a piece, not once in 512 tokens.

ON THE TENSOR CORES (``six_wide``). The first kernel goes through every value for every token by itself: 100 us a block for four tokens, 177 for eight, and from nine on in two launches (a 5090's trace: 0.55 ms a
round of twelve). The second one unpacks a value once, to fp16, for up to sixteen tokens: 211 us a block for one token as for sixteen, so it has the rounds from twelve on. Which one a round takes the
start clocks, for every number of tokens (:data:`SIZES`); its products may be :data:`APART_16` off the exact ones, for a weight is rounded to fp16, as in a prompt's pass. ``FLLIPER_DS41_ENGRAM_TILES`` = 0: the first alone. Read once, at the start.

LAYOUT. llama.cpp keeps a block of 256 values together (128 bytes low bits, 64 high ones, 16 scales, an fp16), its values 64 apart in one byte. Here a row has its fields one behind the other and eight neighbouring values
in one word (:func:`repack`): the same 210 bytes a block, read by a thread in four aligned loads.

WITHOUT A GGUF SET (the EXL3 experts), where the set has another type or shape, and where some of its rows are not the checkpoint's (:func:`find`, asked by the plan and by the loader alike), the six bits are made of the
checkpoint's 16 while they are loaded, on the card, by llama.cpp's own rule for the type (:func:`six_bits`): the same bytes, the same kernels, and nothing is kept on the disk. Only a matrix the kernels do not take is loaded
as it is, and a line says why. Without the kernels, or if their answers are others (:func:`_wrong`), torch opens the matrix: right, and slow.

Third-party projects: llama.cpp (MIT), the format and the rule a value is rounded by (quantize_row_q6_K_ref; the gguf package only reads the type); Basalt (MIT), its ``engram_kernel`` for the gates, see the header of the kernels; gguf (MIT) reads the file. Looked at and not taken: Basalt's product of a six-bit matrix
with more than eight rows (native_mmvq_wide_kquant.cu), on the int8 tensor cores with the rows in 8 bits.

``FLLIPER_DS41_ENGRAM_PACKED`` = 1 (default) | 0: the checkpoint's matrix. Read once, at the start."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_small as S

logger = logging.getLogger(__name__)
MARK, ENV, ENV_TILES = "DS41-ENGRAM-PACK", "FLLIPER_DS41_ENGRAM_PACKED", "FLLIPER_DS41_ENGRAM_TILES"
#: llama.cpp's number of the type; its bytes a block of 256 values
Q6_K, BLOCK = 14, 210
#: columns of a launch's part, rows of its blocks (kMCols, kMRows)
COLS, ROWS = 2048, 64
#: a round's tokens at the most (deepseek_v41_server.ROUND_ROWS)
FEW = 24
#: tokens of one launch on the tensor cores at the most, and the numbers the start clocks both kernels with
WIDE, SIZES = 16, (1, 2, 3, 4, 6, 8, 12, 16)
#: rows that are read, repacked or opened by torch at a time
STEP = 512
#: how far a row of the set may be off the checkpoint's; how far the kernels' answers may be off torch's
FOREIGN, APART, APART_16 = 0.08, 1e-4, 1e-3
OWN = -1
#: llama.cpp's GROUP_MAX_EPS: values below it are nothing
NOTHING = 1e-15


class Found(NamedTuple):
    file: str
    at: int                                  # where the matrix begins in a GGUF file; :data:`OWN` = ``file`` is the checkpoint's, the six bits are still to be made
    rows: int
    cols: int
    layer: int = 0

    @property
    def nbytes(self) -> int:
        return self.rows * self.cols // 256 * BLOCK


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def tiles_on() -> bool:
    return os.environ.get(ENV_TILES, "1").strip().lower() not in ("0", "false", "off", "no")


def name_of(layer: int) -> str:
    return f"layers.{layer}.engram.wkv.weight"


# ---- where it is -------------------------------------------------------------------------------------------------------------------------------------
def find(model_dir: str) -> Tuple[Dict[int, Found], str]:
    """({block: where its matrix comes from}, "") or ({}, why the checkpoint's are loaded in 16 bits)."""
    from flliper.srt.layers.moe import gguf_layout

    if not on():
        return {}, f"{ENV}=0"
    folder, got, why = gguf_layout.experts_source(str(model_dir or "")), {}, "there is none beside the checkpoint"
    if folder and gguf_layout.source_files(folder):
        got, why = _find(str(model_dir or ""), folder)
    if got:
        return got, ""
    got, own = _own(str(model_dir or ""))
    return (got, "") if got else ({}, f"{own}; the GGUF set: {why}")


@functools.lru_cache(maxsize=4)
def _own(model_dir: str) -> Tuple[Dict[int, Found], str]:
    """The same of the checkpoint alone: nothing is read but the headers."""
    from safetensors import safe_open

    try:
        cfg, got = D.V41Config.from_dir(model_dir), {}
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            where = json.load(f)["weight_map"]
        for l in cfg.engram_layers:
            path = os.path.join(model_dir, where[name_of(l)])
            with safe_open(path, "pt") as f:
                rows, cols = f.get_slice(name_of(l)).get_shape()
            if rows != (cfg.hc + 1) * cfg.hidden or rows % ROWS or cols % COLS:
                return {}, f"the kernels take no matrix of {rows} x {cols}"
            got[l] = Found(path, OWN, int(rows), int(cols), int(l))
        return got, "" if got else "the model has no Engram blocks"
    except Exception as exc:  # noqa: BLE001 -- the checkpoint's own matrix is always there
        return {}, f"{type(exc).__name__}: {str(exc).strip()[:300]}"


@functools.lru_cache(maxsize=4)
def _find(model_dir: str, folder: str) -> Tuple[Dict[int, Found], str]:
    try:
        from flliper.srt.expfmt.loaders.gguf import open_checkpoint
        from flliper.srt.layers.moe import gguf_layout

        cfg, got = D.V41Config.from_dir(model_dir), {}
        want, ck = {f"blk.{l}.engram_kv.weight": l for l in cfg.engram_layers}, open_checkpoint(model_dir)
        shape = ((cfg.hc + 1) * cfg.hidden, (int(cfg.engram["engram_max_ngram_size"]) - 1) * int(cfg.engram["engram_n_heads"]) * int(cfg.engram["engram_head_dim"]))
        if shape[0] % ROWS or shape[1] % COLS:
            return {}, f"the kernels take no matrix of {shape[0]} x {shape[1]}"
        for path in ck.files:
            here = {n: (dims, kind) for n, dims, kind, _off in gguf_layout.read_header(path)[1] if n in want}
            for t in ck._reader(path).tensors if here else ():
                if t.name in here:
                    dims, kind = here[t.name]
                    if kind != Q6_K or tuple(dims)[::-1] != shape:
                        return {}, f"{t.name} is of type {kind}, {tuple(dims)[::-1]}, not Q6_K {shape}"
                    got[want[t.name]] = Found(path, int(t.data_offset), *shape)
        if set(got) != set(cfg.engram_layers) or not got:
            return {}, f"the GGUF set has the matrices of the blocks {sorted(got)}, not {sorted(cfg.engram_layers)}"
        return (got, "") if not (why := _foreign(model_dir, got, cfg)) else ({}, why)
    except Exception as exc:  # noqa: BLE001 -- the checkpoint's own matrix is always there
        return {}, f"{type(exc).__name__}: {str(exc).strip()[:300]}"


def _foreign(model_dir: str, got: Dict[int, Found], cfg: Any) -> str:
    """"" or which row of the set is not the checkpoint's: the first, one of the middle and the last of each block's keys and values are read from both (some 100 KiB a block)."""
    from safetensors import safe_open

    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    for l, g in got.items():
        with safe_open(os.path.join(model_dir, where[name_of(l)]), "pt") as f:
            own = f.get_slice(name_of(l))
            if tuple(own.get_shape()) != (g.rows, g.cols):
                return f"{name_of(l)} is {tuple(own.get_shape())} in the checkpoint"
            for r in (0, g.rows // 2, cfg.hc * cfg.hidden, g.rows - 1):
                a, b = own[r: r + 1].float()[0], opened(repack(_read(g, r, 1)))[0]
                far = float((a - b).norm() / a.norm().clamp_min(1e-30))
                if not far <= FOREIGN:
                    return f"row {r} of block {l} is {100 * far:.0f} % off the checkpoint's: another model's"
    return ""


def replaces(model_dir: str, name: str) -> bool:
    """Is this tensor of the checkpoint loaded in six bits, by :func:`load`?"""
    return name in map(name_of, find(model_dir)[0])


def _read(g: Found, first: int, rows: int) -> torch.Tensor:
    """uint8 [rows, blocks, 210] as a GGUF file has them."""
    width = g.cols // 256 * BLOCK
    with open(g.file, "rb") as f:
        f.seek(g.at + first * width)
        raw = bytearray(rows * width)
        if f.readinto(raw) != len(raw):
            raise OSError(f"{g.file} ends in the middle of a matrix")
    return torch.frombuffer(raw, dtype=torch.uint8).view(rows, -1, BLOCK)


def booked(model_dir: str) -> Tuple[Dict[str, int], int]:
    """({name of a checkpoint's tensor: the bytes that stand on the host card in its place}, bytes beside them) for the plan."""
    got, _why = find(model_dir)
    return {name_of(l): g.nbytes for l, g in got.items()}, max((part_bytes(g.rows, g.cols) for g in got.values()), default=0)


def part_bytes(rows: int, cols: int) -> int:
    return 4 * WIDE * rows * (cols // COLS)


def load(model_dir: str, device: Any) -> Dict[int, torch.Tensor]:
    """{block: its matrix, repacked, uint8 [rows, cols / 256 * 210] on ``device``}; {} = the checkpoint's are loaded."""
    got, why = find(model_dir)
    if why:
        logger.info("%s not used (%s): the Engram blocks multiply by the checkpoint's matrix in 16 bits", MARK, why)
        return {}
    from safetensors import safe_open

    t0, out = time.perf_counter(), {}
    for l, g in got.items():
        w = out[l] = torch.empty((g.rows, g.cols // 256 * BLOCK), dtype=torch.uint8, device=device)
        with (safe_open(g.file, "pt") if g.at == OWN else contextlib.nullcontext()) as f:
            own = f.get_slice(name_of(l)) if f is not None else None
            for a in range(0, g.rows, STEP):
                e = min(a + STEP, g.rows)
                w[a:e] = repack(_read(g, a, e - a).to(device) if own is None else six_bits(own[a:e].to(device)))
    logger.info("%s the matrices of the Engram blocks %s %s: %.0f MiB, %.0f less than the checkpoint's, %.1f s (%s=0: the checkpoint's)", MARK, sorted(out),
                "are the checkpoint's, rounded to six bits" if next(iter(got.values())).at == OWN else "come from the GGUF set in six bits", sum(g.nbytes for g in got.values()) / 2**20,
                sum(2 * g.rows * g.cols - g.nbytes for g in got.values()) / 2**20, time.perf_counter() - t0, ENV)
    return out


# ---- the format --------------------------------------------------------------------------------------------------------------------------------------
def six_bits(x: torch.Tensor) -> torch.Tensor:
    """uint8 [n, B, 210]: the rows ``x`` [n, 256 B] in llama.cpp's Q6_K, by the steps of its quantize_row_q6_K_ref (ggml-quants.c, MIT). Every 16 values get the scale that leaves the least error, weighed with their squares, out of
    nineteen around the one their largest value asks for; 256 values share an fp16 the scales are eight bits of; the values are rounded once more by what that leaves of their scale."""
    n, b = int(x.shape[0]), int(x.shape[1]) // 256
    v = x.to(torch.float32).reshape(n * b, 16, 16)
    top = v.gather(-1, v.abs().argmax(-1, keepdim=True))
    some, weight, scale, best = top.abs() >= NOTHING, v * v, None, None
    for step in (0, *range(-9, 0), *range(1, 10)):
        l = torch.where(some, v * (-(32 + 0.1 * step) / torch.where(some, top, 1.0)), 0.0).round_().clamp_(-32, 31)
        with_x, with_l = (weight * v * l).sum(-1), (weight * l * l).sum(-1)
        one = with_x / with_l.clamp_min(torch.finfo(torch.float32).tiny)
        if scale is None:
            scale, best = one, one * with_x
        else:
            better = (with_l > 0) & (with_x * with_x > best * with_l)
            scale, best = torch.where(better, one, scale), torch.where(better, one * with_x, best)
    most = scale.gather(-1, scale.abs().argmax(-1, keepdim=True))
    there = most.abs() >= NOTHING
    inv = torch.where(there, -128.0 / torch.where(there, most, 1.0), 0.0)
    d = torch.where(there, 1.0 / torch.where(there, inv, 1.0), 0.0).to(torch.float16)
    scales = (inv * scale).round_().clamp_(-128, 127)
    each = (d.float() * scales)[..., None]
    q = torch.where(each != 0, (v / torch.where(each != 0, each, 1.0)).round_().clamp_(-32, 31) + 32, 32.0 * there[..., None]).to(torch.uint8).reshape(n, b, 2, 4, 32)
    low, high = q & 15, q >> 4
    lows = torch.stack([low[..., 0, :] | (low[..., 2, :] << 4), low[..., 1, :] | (low[..., 3, :] << 4)], -2)
    highs = high[..., 0, :] | (high[..., 1, :] << 2) | (high[..., 2, :] << 4) | (high[..., 3, :] << 6)
    return torch.cat([lows.reshape(n, b, 128), highs.reshape(n, b, 64), scales.to(torch.int8).view(torch.uint8).reshape(n, b, 16), d.contiguous().view(torch.uint8).reshape(n, b, 2)], -1)


def repack(raw: torch.Tensor) -> torch.Tensor:
    """uint8 [n, B, 210], blocks of llama.cpp (ggml-quants.c, dequantize_row_q6_K), as [n, 210 B]: the low four bits of eight neighbouring values a uint32, their high two a uint16, the scales, the fp16s."""
    n, b = int(raw.shape[0]), int(raw.shape[1])
    lo, hi = raw[..., :128].unflatten(-1, (2, 2, 32)), raw[..., 128:192].unflatten(-1, (2, 1, 32))          # [n, B, half, bytes of 32 values]; the high bits of all four 32s in one byte
    low = torch.cat([lo & 15, lo >> 4], -2).reshape(n, b, 32, 8)                                                # (a half's values 0..63 are the low nibbles, 64..127 the high ones)
    high = torch.cat([(hi >> s) & 3 for s in (0, 2, 4, 6)], -2).reshape(n, b, 32, 8)
    lows = low[..., 0::2] | (low[..., 1::2] << 4)
    highs = high[..., 0::4] | (high[..., 1::4] << 2) | (high[..., 2::4] << 4) | (high[..., 3::4] << 6)
    return torch.cat([lows.reshape(n, -1), highs.reshape(n, -1), raw[..., 192:208].reshape(n, -1), raw[..., 208:].reshape(n, -1)], -1)


def opened(w: torch.Tensor) -> torch.Tensor:
    """fp32 [n, 256 B] of :func:`repack`'s rows, by torch."""
    n, b = int(w.shape[0]), int(w.shape[1]) // BLOCK
    lows, highs, scales, d = w.split([128 * b, 64 * b, 16 * b, 2 * b], -1)
    low = torch.stack([lows & 15, lows >> 4], -1).reshape(n, -1)
    high = torch.stack([(highs >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(n, -1)
    q = (low | (high << 4)).float() - 32.0
    s = scales.contiguous().view(torch.int8).float().unflatten(-1, (b, 16)) * d.contiguous().view(torch.float16).float()[..., None]
    return (q.unflatten(-1, (b, 16, 16)) * s[..., None]).reshape(n, -1)


# ---- the products ------------------------------------------------------------------------------------------------------------------------------------
class Pack:
    """The Engram blocks' matrices and what multiplies by them. ``w`` = :func:`load`'s, ``gate`` = {block: fp32 [streams, D], what a stream's product with its key is weighed with}; ``small`` = the kernels, None = torch."""

    def __init__(self, w: Dict[int, torch.Tensor], gate: Dict[int, torch.Tensor], eps: float, small: Any = None):
        self.w, self.gate, self.eps, self.small = w, gate, float(eps), small
        first = next(iter(w.values()))
        (self.hc, self.hidden), self.rows, self.cols = (int(v) for v in next(iter(gate.values())).shape), int(first.shape[0]), int(first.shape[1]) // BLOCK * 256
        #: the sums of a round's product; read before the next block's are made
        self.part = torch.empty(part_bytes(self.rows, self.cols) // 4, dtype=torch.float32, device=first.device)
        #: where a recorded round opens its matrix (:meth:`stands`)
        self.place: Optional[torch.Tensor] = None
        #: tokens (:data:`SIZES`) -> the tensor cores are faster (:func:`_clock`); nothing = the first kernel alone
        self.wide: Dict[int, bool] = {}

    def stands(self) -> None:
        """In front of the first recording: the card's scratch for unpacked weights as it is now, held for good. A recording has its address, and it is given up for a larger one as soon as somebody needs that: the slices of the head are
        four times as wide as any of a block's, so the first prompt that asks for the log probabilities of 64 tokens would take the memory from under every round of more than :data:`FEW` rows, and from under all of them where the kernels are not in use."""
        from flliper.srt.layers.quantization import exl3

        self.place = exl3._unpack_buffer(self.part.device, self.hidden * self.cols)

    def takes(self, h: torch.Tensor) -> bool:
        return self.small is not None and 0 < int(h.shape[0]) <= FEW and h.dtype == torch.float32 and h.is_contiguous() and not h.data_ptr() & 15

    def few(self, l: int, h: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
        """The streams ``h`` fp32 [T, n, D] of a round's tokens with block ``l``'s update, as many tokens a launch as :meth:`launch` says; ``got`` [T, ...] = their table rows."""
        x, k = got.flatten(1), self.small
        if not self.takes(h) or tuple(h.shape[1:]) != (self.hc, self.hidden) or tuple(x.shape) != (int(h.shape[0]), self.cols):          # (the kernels take addresses: they would write past the end of a narrower answer)
            raise ValueError(f"{MARK}: streams {tuple(h.shape)} {h.dtype} and table rows {tuple(x.shape)}, not [tokens, {self.hc}, {self.hidden}] in fp32 and [tokens, {self.cols}]")
        out = torch.empty_like(h)
        a, as_ = 0, {}
        while a < int(h.shape[0]):
            T, wide = self.launch(int(h.shape[0]) - a)
            if wide not in as_:                                  # (the one kernel reads the rows in fp16, the other in fp32)
                as_[wide] = x.to(torch.float16 if wide else torch.float32).contiguous()
            k._go(k._six_wide if wide else k._six, (S.SixWide if wide else S.Six)(self.w[l].data_ptr(), as_[wide][a:].data_ptr(), self.part.data_ptr(), self.rows, self.cols, T), x)
            k._go(k._mix, S.Mix(h[a:].data_ptr(), self.part.data_ptr(), self.gate[l].data_ptr(), out[a:].data_ptr(), T, self.hc, self.hidden, self.cols // COLS, self.eps), h)
            a += T
        return out

    def launch(self, tokens: int) -> Tuple[int, bool]:
        """(how many of the next ``tokens`` one launch takes, on the tensor cores?)."""
        size = next((n for n in SIZES if tokens <= n), SIZES[-1])
        if tokens > S.TOKENS:
            return (min(tokens, WIDE), True) if self.wide.get(size) else (S.TOKENS, bool(self.wide.get(S.TOKENS)))
        return tokens, bool(self.wide.get(size))

    def open(self, l: int, c: int, recorded: bool = False) -> torch.Tensor:
        """fp16 [D, cols]: the rows that make stream ``c``'s key (``c`` = the number of streams: the value), in the card's one scratch for unpacked weights, or where the ``recorded`` rounds have it."""
        from flliper.srt.layers.quantization import exl3

        w = self.w[l][c * self.hidden: (c + 1) * self.hidden]
        if recorded and self.place is None:
            raise RuntimeError(f"{MARK}: a round opens its matrix, and nobody holds the place for it")
        out = (self.place if recorded else exl3._unpack_buffer(w.device, self.hidden * self.cols))[: self.hidden * self.cols].view(self.hidden, self.cols)
        if self.small is None:
            for a in range(0, self.hidden, STEP):
                out[a: a + STEP] = opened(w[a: a + STEP])
        else:
            self.small._go(self.small._open_rows, S.Open(w.data_ptr(), out.data_ptr(), self.hidden, self.cols), w)
        return out

    def many(self, l: int, n: int, got: Callable[[int, int], torch.Tensor], stream: Callable[[int, int, int], torch.Tensor], write: Callable[[int, int, torch.Tensor, torch.Tensor], None], image: Optional[torch.Tensor] = None,
             recorded: bool = False) -> None:
        """A piece of ``n`` tokens, ``D.PIECE_ROWS`` at a time: ``got(a, e)`` = their table rows, ``stream(a, e, c)`` = fp32 [e - a, D], their stream ``c``; ``write(a, e, gate, value)`` adds ``gate`` [e - a, streams, 1] x
        ``value`` [e - a, 1, D]. ``image`` = which of them are an image's: their streams stay as they are."""
        ranges, d = [(a, min(a + D.PIECE_ROWS, n)) for a in range(0, n, D.PIECE_ROWS)], self.hidden
        rows = lambda a, e: got(a, e).flatten(1).to(torch.float16)  # noqa: E731
        gate = torch.empty((n, self.hc), dtype=torch.float32, device=self.part.device)
        for c in range(self.hc):
            w = self.open(l, c, recorded).T
            for a, e in ranges:
                gate[a:e, c] = gates(stream(a, e, c), (rows(a, e) @ w).float(), self.gate[l][c], self.eps)
        if image is not None:
            gate.masked_fill_(image[:, None], 0.0)
        w = self.open(l, self.hc, recorded).T
        for a, e in ranges:
            write(a, e, gate[a:e, :, None], (rows(a, e) @ w).float()[:, None])

    def mix(self, l: int, h: torch.Tensor, got: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``D.Engram.mix`` by these matrices."""
        if image is None and self.takes(h):
            return self.few(l, h, got)
        out = torch.empty_like(h)

        def write(a: int, e: int, gate: torch.Tensor, value: torch.Tensor) -> None:
            out[a:e] = h[a:e].float() + gate * value

        self.many(l, int(h.shape[0]), lambda a, e: got[a:e], lambda a, e, c: h[a:e, c].float(), write, image, int(h.shape[0]) <= D.FEW_ROWS[0])
        return out


def gates(x: torch.Tensor, key: torch.Tensor, weigh: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 [T] of rows [T, D]: how much of the value a stream takes."""
    dot = (x * weigh * key).sum(-1) * torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps) * int(x.shape[-1]) ** -0.5
    return torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))


# ---- at the start ------------------------------------------------------------------------------------------------------------------------------------
def _wrong(p: Pack) -> str:
    """"" or why not: made-up tokens by the model's own matrices against torch in fp32, on some rows of every key and the value."""
    dev, g = p.part.device, torch.Generator("cpu").manual_seed(1)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(dev)  # noqa: E731
    some = torch.cat([torch.arange(c * p.hidden + a, c * p.hidden + a + 32) for c in range(p.hc + 1) for a in (0, p.hidden - 32)]).to(dev)
    for l, w in p.w.items():
        true = opened(w[some])
        for T in ((1, 5, S.TOKENS, 12, WIDE) if p.wide else (1, 2, 3, S.TOKENS)):
            x, h = made(T, p.cols), made(T, p.hc, p.hidden)
            if p.wide:
                x = x.half().float()                             # (as the tables' rows are)
            p.part.fill_(float("nan"))
            out = p.few(l, h, x)
            got = p.part[: p.cols // COLS * T * p.rows].view(-1, T, p.rows).sum(0)
            if not S._off(got[:, some], x @ true.T) <= (APART_16 if p.wide else APART):
                return f"the products of {T} token(s) with block {l}'s matrix are not torch's"
            key, value = got[:, : p.hc * p.hidden].unflatten(-1, (p.hc, p.hidden)), got[:, None, p.hc * p.hidden:]
            y = torch.stack([gates(h[:, c], key[:, c], p.gate[l][c], p.eps) for c in range(p.hc)], 1)
            if not S._off(out - h, y[..., None] * value) <= 10 * APART:
                return f"the streams of {T} token(s) behind block {l}'s update are not torch's"
        for c in range(p.hc + 1):
            mine = (some >= c * p.hidden) & (some < (c + 1) * p.hidden)
            if not S._off(p.open(l, c)[some[mine] - c * p.hidden], true[mine]) <= 1e-3:
                return f"part {c} of block {l}'s matrix is opened to something else"
    return ""


def _clock(p: Pack) -> str:
    """us of a block's product and update by the number of tokens, the matrices in turn (none stands in the card's L2): by the first kernel, and on the tensor cores, which the round takes where they are faster (``p.wide``)."""
    whole, why, wide, said = dict.fromkeys(SIZES, True), "", {}, []
    if not tiles_on():
        why = f"{ENV_TILES}=0"
    else:
        p.wide = whole
        try:
            why = _wrong(p)
        except Exception as exc:  # noqa: BLE001 -- the first kernel is there
            why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
        if why:
            logger.error("%s its product on the tensor cores is NOT IN USE: %s", MARK, why)
    p.wide = {}

    def way(tiles: bool, x: torch.Tensor, h: torch.Tensor) -> List[torch.Tensor]:
        p.wide = whole if tiles else {}
        return [p.few(l, h, x) for l in p.w]

    try:
        for T in SIZES:
            x, h = (torch.ones(s, dtype=torch.float32, device=p.part.device) for s in ((T, p.cols), (T, p.hc, p.hidden)))          # (torch's default type is the model's own while its weights are loaded)
            us = [v / len(p.w) for v in S.card_times([lambda t=t: way(t, x, h) for t in ((False,) if why else (False, True))], p.part.device)]
            wide[T] = us[-1] < us[0]
            said.append(f"{T}: " + " -> ".join(f"{v:.0f}" for v in us) + ("" if why or wide[T] else " (stays)"))
    except RuntimeError as exc:                              # (without a time the first kernel has them all)
        wide, said = {}, [f"no time ({str(exc).strip()[:200]})"]
    p.wide = {} if why else wide
    return ", ".join(said) + (f" (the tensor cores left out: {why})" if why else f" (the second time: the tensor cores; {ENV_TILES}=0: without them)")


def of(w: Dict[int, torch.Tensor], t: Any) -> Optional[Pack]:
    """For the text model ``t``; ``w`` = :func:`load`'s (none: None). Never inside a recording."""
    if not w:
        return None
    gate = {l: (t.get(f"layers.{l}.engram.q_weight") * t.get(f"layers.{l}.engram.k_weight")).contiguous() for l in w}
    p, why, t0 = Pack(w, gate, t.cfg.eps), "no card", time.perf_counter()
    if t.device.type == "cuda":
        try:
            p.small = S.Small()
            with torch.no_grad():
                why = _wrong(p) or ""
                times = "" if why else _clock(p)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel: said, and torch opens the matrix
            why = f"{type(exc).__name__}: {str(exc).strip()[:600]}"
    if why:
        p.small = None
        logger.error("%s its kernels are NOT IN USE: %s. The Engram blocks open their matrix by torch for every round: right, and some ms a round slower (%s=0: the checkpoint's matrix)", MARK, why, ENV)
    else:
        logger.info("%s right after %.1f s: an Engram block of a round in two launches, us a block by the number of tokens: %s", MARK, time.perf_counter() - t0, times)
    return p
