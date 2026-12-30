# SPDX-License-Identifier: Apache-2.0
"""A DeepSeek-V4.1 prompt's attention in one launch.

Fremdprojekt: ExLlamaV3 1.7.5 (MIT, turboderp), modules/attention_fn/dsa_triton.py ``_dsa_attn_kernel`` -- taken over: a program a (token, block of heads), the window's rows and then the token's
picked rows a tile at a time against a running maximum, the products in fp16 through the tensor cores, the sums turned back and stored group by group. Ours: the picked rows are unpacked here from this
model's table (``deepseek_v41.pack_rows``: 288 bytes a row instead of 2 KiB in fp32, and nobody writes them down in between), the queries are turned here, the sums are rounded to e4m3 here.

Imports triton: loaded at the first prompt (``deepseek_v41_kernels.attend``). The helpers stand beside the kernel because Triton's interpreter looks for them among the module's names."""

import triton
import triton.language as tl


@triton.jit
def _fp16(bits):
    return bits.to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _packed(t_ptr, i, ok, D: tl.constexpr, R: tl.constexpr, BLK: tl.constexpr, BN: tl.constexpr):
    """fp16 [BN, D] of the table's rows ``i``, read as words (R a row): eight e2m1 codes a word, then an e4m3 scale a BLK values. Both formats are fp16's own top bits with another bias (2^14 and 2^8);
    their product has five bits at most, fp16 holds it. A thread keeps the eight codes of its word: read as bytes, half of each, the loop was twice as long and spilled 7 KiB a thread."""
    W: tl.constexpr = D // 8
    at = i[:, None] * R
    w = tl.load(t_ptr + at + tl.arange(0, W)[None, :], mask=ok[:, None], other=0)
    s = tl.load(t_ptr + at + W + tl.arange(0, D // BLK // 4)[None, :], mask=ok[:, None], other=0)
    s = tl.reshape((s[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :]) & 255, [BN, D // BLK])
    s = _fp16(((s & 127) << 7) | ((s & 128) << 8)) * 256.0
    s = tl.reshape(tl.broadcast_to(s[:, :, None], [BN, D // BLK, BLK // 8]), [BN, W])
    c = (w[:, :, None] >> (tl.arange(0, 8) * 4)[None, None, :]) & 15
    v = _fp16(((c & 7) << 9) | ((c & 8) << 12)) * 16384.0
    return tl.reshape(v * s[:, :, None], [BN, D])


@triton.jit
def _tile(q, v, ok, unit, m, tot, acc):
    """One tile of rows into the running softmax: ``m`` = the largest score so far (log2), ``tot`` / ``acc`` = the sums of the weights and of the weighted rows, relative to it."""
    s = tl.where(ok[None, :], tl.dot(q, tl.trans(v)) * unit, -float("inf"))
    top = tl.maximum(m, tl.max(s, axis=1))
    p = tl.exp2(s - top[:, None])
    keep = tl.exp2(m - top)
    return top, tot * keep + tl.sum(p, axis=1), tl.dot(p.to(tl.float16), v, acc=acc * keep[:, None])


@triton.jit
def _e4m3(v, up, down):
    """The nearest fp8 e4m3 value under the block's scale, ties to even (``deepseek_v41_kernels._row`` has the same steps)."""
    v = tl.minimum(tl.maximum(v * down, -448.0), 448.0)
    g = tl.maximum((v.to(tl.int32, bitcast=True) >> 23) & 0xFF, 121) - 3
    q = v * ((254 - g) << 23).to(tl.float32, bitcast=True)
    q = tl.where(q >= 0, (q + 8388608.0) - 8388608.0, (q - 8388608.0) + 8388608.0)
    return q * (g << 23).to(tl.float32, bitcast=True) * up


@triton.jit(do_not_specialize=["first", "own", "T"])
def attend(q_ptr, c_ptr, s_ptr, v_ptr, t_ptr, i_ptr, n_ptr, k_ptr, o_ptr, first, own, T, unit, window, H: tl.constexpr, D: tl.constexpr, TURN: tl.constexpr, G: tl.constexpr,
           R: tl.constexpr, BLK: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, OWN: tl.constexpr):
    HB: tl.constexpr = (H + BH - 1) // BH
    P: tl.constexpr = D // 2
    pid = tl.program_id(0)                                               # (a token's head blocks one behind the other: they read the same rows)
    t = pid // HB
    h = (pid % HB) * BH + tl.arange(0, BH)
    d, k = tl.arange(0, D), tl.arange(0, P)
    turned = k >= P - TURN // 2                                          # (neighbouring values are a pair; only the last TURN of a row turn)
    c = tl.load(c_ptr + t * (TURN // 2) + k - (P - TURN // 2), mask=turned, other=1.0)[None, :]
    s = tl.load(s_ptr + t * (TURN // 2) + k - (P - TURN // 2), mask=turned, other=0.0)[None, :]
    q = tl.load(q_ptr + (t * H + h)[:, None] * D + d[None, :], mask=h[:, None] < H, other=0.0).to(tl.float32)
    a, b = tl.split(tl.reshape(q, [BH, P, 2]))
    q = tl.reshape(tl.join(a * c - b * s, a * s + b * c), [BH, D]).to(tl.float16)
    m = tl.load(k_ptr + h, mask=h < H, other=0.0) * 1.4426950408889634   # (the head's sink: a weight with no row)
    tot = tl.full([BH], 1.0, tl.float32)
    acc = tl.zeros([BH, D], tl.float32)
    last = first + t
    for n0 in tl.range(tl.maximum(last + 1 - window, 0), last + 1, BW, num_stages=1):
        n = n0 + tl.arange(0, BW)
        ok = n <= last
        v = tl.load(v_ptr + n[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float16)
        m, tot, acc = _tile(q, v, ok, unit, m, tot, acc)
    if OWN:
        seen = tl.load(n_ptr + t)
        for n0 in range(0, own, BN):
            n = n0 + tl.arange(0, BN)
            i = tl.load(i_ptr + t * own + n, mask=n < own, other=-1).to(tl.int64)
            ok = (i >= 0) & (i < seen)
            m, tot, acc = _tile(q, _packed(t_ptr, i, ok, D, R, BLK, BN), ok, unit, m, tot, acc)
    a, b = tl.split(tl.reshape(acc / tot[:, None], [BH, P, 2]))
    z = a * c + b * s                                                    # the other way
    b = tl.reshape(b * c - a * s, [BH, P // 16, 16])
    a = tl.reshape(z, [BH, P // 16, 16])
    x = tl.maximum(tl.maximum(tl.max(tl.abs(a), axis=2), tl.max(tl.abs(b), axis=2)), 1e-4) / 448.0           # one power of two a 32 values (quant_e4m3)
    e = x.to(tl.int32, bitcast=True)
    e = (e >> 23) + tl.where((e & 0x7FFFFF) != 0, 1, 0)
    up, down = (e << 23).to(tl.float32, bitcast=True)[:, :, None], ((254 - e) << 23).to(tl.float32, bitcast=True)[:, :, None]
    o = tl.reshape(tl.join(_e4m3(a, up, down), _e4m3(b, up, down)), [BH, D])
    at = (h // G) * (T * G * D) + t * (G * D) + (h % G) * D
    tl.store(o_ptr + at[:, None] + d[None, :], o, mask=h[:, None] < H)
