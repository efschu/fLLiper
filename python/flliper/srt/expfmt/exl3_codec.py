# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (1): the EXL3 trellis codec as plain numpy -- the REFERENCE every EXL3 kernel of Form B is checked against, and the
loader's way from an EXL3 linear to its weight matrix.

Fremdprojekt: ExLlamaV3 (turboderp-org, MIT), v1.6.7 -- the definitions are read from its sources, no code is copied:
``exllamav3_ext/quant/exl3_dq.cuh`` (the bit window of an element), ``quant/codebook.cuh`` (state -> value, three codebooks),
``quant/reconstruct.cu`` (element -> position in the 16 x 16 tile), ``modules/quant/exl3.py`` ``get_weight_tensor`` (the two
Hadamard rotations and the sign/scale vectors).

One EXL3 linear ``in -> out`` is three tensors (+ a marker naming the codebook):
  ``trellis``  int16 [in/16, out/16, 16 K]   one 16 x 16 tile of the inner matrix per entry, K bits per element (256 K bits, tail-biting);
                                             K is an integer 1..8 or, with the mul1 codebook, a half step 1.5 / 2.5 / 3.5
  ``suh``      fp16  [in]                    input side signs x scales
  ``svh``      fp16  [out]                   output side signs x scales
  ``W[in, out] = diag(suh) . H . T . H . diag(svh)``, ``H`` = blockwise Sylvester Hadamard of order 128, scaled by 128 ** -0.5;
  ``y = x @ W``. A torch / SGLang ``weight`` is ``W.T`` ([out, in]).

An element's value is a function of a 16-bit STATE: the 16 bits of the tile's bit stream that END at bit ``floor((e + 1) K)`` (at a half
step the odd elements carry the extra bit: ``frac.cu`` / ``exl3_dq.cuh`` ``dq8_half`` of ExLlamaV3 v1.7.6; the stream is the
tile's uint32 words, most significant bit first, read cyclically). ``value = codebook[state]`` -- 65536 fp16 values per codebook.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple, Union

import numpy as np

__all__ = ["CODEBOOKS", "Exl3CodecError", "codebook_of_markers", "codebook_table", "tile_positions", "HALF_RATES", "as_rate", "rate_of_words", "bits_of_trellis", "decode_states",
           "decode_inner", "hadamard128", "rotate_rows", "rotate_cols", "reconstruct_weight", "linear_geometry", "linear_bytes"]

#: codebook name -> the id the ExLlamaV3 kernels use (``cb``): 0 = 3INST (the default), 1 = mcg, 2 = mul1
CODEBOOKS = {"3inst": 0, "mcg": 1, "mul1": 2}
HAD = 128
TILE = 16
#: the half steps ExLlamaV3 stores and computes, mul1 codebook only
HALF_RATES = (1.5, 2.5, 3.5)
#: bits an element: an int, or a float for a half step (never a truncated int)
Rate = Union[int, float]


class Exl3CodecError(ValueError):
    """An EXL3 tensor this codec does not read (shape, bit rate, codebook) -- named, never guessed."""


def codebook_of_markers(names) -> str:
    """The codebook of one linear from the marker tensors beside its trellis (``<base>.mcg`` / ``<base>.mul1``; neither = 3INST)."""
    names = set(names)
    if "mcg" in names and "mul1" in names:
        raise Exl3CodecError("an EXL3 linear with both codebook markers (mcg and mul1)")
    return "mcg" if "mcg" in names else ("mul1" if "mul1" in names else "3inst")


def _f16(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16)


@lru_cache(maxsize=None)
def codebook_table(codebook: str) -> np.ndarray:
    """fp16 [65536]: the value of every state. Computed in float64 (every intermediate is exact there) and rounded ONCE to fp16 -- the
    kernels' single fp16 add / fused multiply-add."""
    if codebook not in CODEBOOKS:
        raise Exl3CodecError(f"EXL3 codebook {codebook!r} not in {tuple(CODEBOOKS)}")
    s = np.arange(65536, dtype=np.uint64)
    if codebook == "mul1":
        x = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
        bsum = (x & np.uint64(0xFF)) + ((x >> np.uint64(8)) & np.uint64(0xFF)) + ((x >> np.uint64(16)) & np.uint64(0xFF)) + (x >> np.uint64(24))
        h = _f16((np.uint64(0x6400) + bsum).astype(np.uint16)).astype(np.float64)          # = 1024 + byte sum
        k_inv = float(_f16(np.array([0x1EEE]))[0])                                          # ~ 1 / 147.7
        k_bias = float(_f16(np.array([0xC931]))[0])                                         # ~ -10.39
        out = (h * k_inv + k_bias).astype(np.float16)                                       # __hfma: one rounding
    else:
        x = (s * np.uint64(0xCBAC1FED if codebook == "mcg" else 89226354)) & np.uint64(0xFFFFFFFF)
        if codebook == "3inst":
            x = (x + np.uint64(64248484)) & np.uint64(0xFFFFFFFF)
        x = (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
        lo = _f16((x & np.uint64(0xFFFF)).astype(np.uint16)).astype(np.float64)
        hi = _f16((x >> np.uint64(16)).astype(np.uint16)).astype(np.float64)
        out = (lo + hi).astype(np.float16)                                                  # __hadd: one rounding
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def tile_positions() -> Tuple[np.ndarray, np.ndarray]:
    """(row, col) of element ``e`` (0..255) inside its 16 x 16 tile. The stream order is the tensor-core B-fragment order of the kernels
    (``reconstruct.cu``: 32 lanes x 8 elements): ``e = 8 lane + j`` ->
    row ``2 (lane % 4) + (j & 1) + 8 ((j >> 1) & 1)``, col ``2 (lane // 8) + ((lane >> 2) & 1) + 8 (j >> 2)``."""
    e = np.arange(256)
    lane, j = e // 8, e % 8
    row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    col = 2 * (lane // 8) + ((lane >> 2) & 1) + 8 * (j >> 2)
    assert len(set(zip(row.tolist(), col.tolist()))) == 256
    return row, col


def as_rate(k) -> Rate:
    """``k`` as this package carries a bit rate: an int, or a float of HALF_RATES. ``int(k)`` would turn 2.5 into 2 without a word."""
    if float(k) in HALF_RATES:
        return float(k)
    if float(k) != int(k) or not 1 <= int(k) <= 8:
        raise Exl3CodecError(f"EXL3 bit rate {k!r}: not in 1..8 or {HALF_RATES}")
    return int(k)


def rate_of_words(words: int) -> Rate:
    """K of a tile of ``words`` int16: an int 1..8, or a float of HALF_RATES. Anything else is refused by name."""
    n = int(words)
    if n % 16 == 0 and 1 <= n // 16 <= 8:
        return n // 16
    if n / 16.0 in HALF_RATES:
        return n / 16.0
    raise Exl3CodecError(f"EXL3 trellis with {n} int16 per tile: a bit rate of {n / 16.0}, not in 1..8 or {HALF_RATES}")


def bits_of_trellis(trellis) -> Rate:
    """K of a trellis tensor ([.., 16 K] int16)."""
    return rate_of_words(trellis.shape[-1])


def decode_states(trellis: np.ndarray) -> np.ndarray:
    """uint16 [.., 256]: the state of every element of every tile, in stream order."""
    t = np.ascontiguousarray(trellis)
    if t.dtype != np.int16:
        raise Exl3CodecError(f"EXL3 trellis dtype {t.dtype}, expected int16")
    k = bits_of_trellis(t)
    by = t.view(np.uint32).byteswap().view(np.uint8)        # [.., 32 K] bytes: the stream, most significant bit first
    nby = int(32 * k)
    b1 = (np.arange(256) + 1) * int(2 * k) // 2             # the window of element e ends at bit floor((e + 1) K)
    j = (b1 - 1) // 8                                       # the byte holding the window's last bit
    sh = (8 * (j + 1) - b1).astype(np.uint32)
    v = (by[..., (j - 2) % nby].astype(np.uint32) << 16) | (by[..., (j - 1) % nby].astype(np.uint32) << 8) | by[..., j % nby]
    return ((v >> sh) & 0xFFFF).astype(np.uint16)


def decode_inner(trellis: np.ndarray, codebook: str) -> np.ndarray:
    """fp16 [in, out]: the inner matrix ``T`` of one linear (trellis [in/16, out/16, 16 K])."""
    if trellis.ndim != 3:
        raise Exl3CodecError(f"EXL3 trellis of shape {tuple(trellis.shape)}, expected [in/16, out/16, 16 K]")
    ki, no = int(trellis.shape[0]), int(trellis.shape[1])
    if bits_of_trellis(trellis) in HALF_RATES and codebook != "mul1":
        raise Exl3CodecError(f"EXL3 trellis of {bits_of_trellis(trellis)} bits with the codebook {codebook!r}: half steps exist with mul1 only")
    vals = codebook_table(codebook)[decode_states(trellis)]             # [ki, no, 256] in stream order
    row, col = tile_positions()
    tiles = np.empty((ki, no, TILE, TILE), dtype=np.float16)
    tiles[:, :, row, col] = vals
    return np.ascontiguousarray(tiles.transpose(0, 2, 1, 3)).reshape(ki * TILE, no * TILE)


@lru_cache(maxsize=None)
def hadamard128() -> np.ndarray:
    """float32 [128, 128]: the Sylvester Hadamard matrix of order 128 times 128 ** -0.5 (symmetric, its own inverse)."""
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < HAD:
        h = np.block([[h, h], [h, -h]])
    h = (h / np.sqrt(np.float32(HAD))).astype(np.float32)
    h.setflags(write=False)
    return h


def _fwht128_last(a: np.ndarray) -> np.ndarray:
    """The 128-point Walsh-Hadamard transform (Sylvester order) along the last axis, times 128 ** -0.5: seven butterfly stages of
    float32 adds in a FIXED order -- the same bits whatever the other axes are (a matrix product's summation order follows the
    BLAS kernel picked for the shape; a weight unpacked in column chunks must equal the one unpacked whole)."""
    lead = a.shape[:-1]
    a = np.asarray(a, dtype=np.float32)
    h = 1
    while h < HAD:
        a = a.reshape(lead + (HAD // (2 * h), 2, h))
        x, y = a[..., 0, :], a[..., 1, :]
        a = np.stack((x + y, x - y), axis=-2).reshape(lead + (HAD,))
        h *= 2
    return a * np.float32(HAD ** -0.5)


def rotate_rows(w: np.ndarray) -> np.ndarray:
    """``H . w`` along axis 0 (the input side), blockwise in 128."""
    k, n = w.shape
    if k % HAD:
        raise Exl3CodecError(f"EXL3 input width {k} is not a multiple of {HAD}")
    t = _fwht128_last(np.ascontiguousarray(w.reshape(k // HAD, HAD, n).transpose(0, 2, 1)))
    return np.ascontiguousarray(t.transpose(0, 2, 1)).reshape(k, n)


def rotate_cols(w: np.ndarray) -> np.ndarray:
    """``w . H`` along axis 1 (the output side), blockwise in 128."""
    k, n = w.shape
    if n % HAD:
        raise Exl3CodecError(f"EXL3 output width {n} is not a multiple of {HAD}")
    return _fwht128_last(w.reshape(k, n // HAD, HAD)).reshape(k, n)


def reconstruct_weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, codebook: str, *, torch_layout: bool = False,
                       out_rows: Optional[int] = None) -> np.ndarray:
    """float32 ``W[in, out]`` of one EXL3 linear (``torch_layout``: ``W.T`` = [out, in], a torch ``weight``). The order of the steps is
    ExLlamaV3's ``get_weight_tensor``: rotate the input side, scale by ``suh``, rotate the output side, scale by ``svh`` (float32
    throughout). ``out_rows`` = the linear's true output width when the stored one is padded to a multiple of 128."""
    w = decode_inner(trellis, codebook).astype(np.float32)
    k, n = w.shape
    suh, svh = np.asarray(suh), np.asarray(svh)
    if suh.shape != (k,) or svh.shape != (n,):
        raise Exl3CodecError(f"EXL3 linear {k} -> {n} with suh {suh.shape} / svh {svh.shape}")
    w = rotate_rows(w)
    w *= suh.astype(np.float32)[:, None]
    w = rotate_cols(w)
    w *= svh.astype(np.float32)[None, :]
    if out_rows is not None:
        w = w[:, : int(out_rows)]
    return np.ascontiguousarray(w.T) if torch_layout else w


def linear_geometry(trellis_shape) -> Tuple[int, int, Rate]:
    """(in, out, K) of a trellis shape [in/16, out/16, 16 K]."""
    ki, no, n = (int(x) for x in trellis_shape)
    return ki * TILE, no * TILE, rate_of_words(n)


def linear_bytes(in_features: int, out_features: int, k: Rate) -> int:
    """Payload bytes of one EXL3 linear as Form B holds it: trellis + suh + svh (the codebook marker is not payload)."""
    return int(in_features) * int(out_features) * int(2 * k) // 16 + 2 * int(in_features) + 2 * int(out_features)
