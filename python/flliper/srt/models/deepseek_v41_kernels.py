# SPDX-License-Identifier: Apache-2.0
"""Fused kernels of DeepSeek-V4.1's small arithmetic. ``hc_mix``: what a hyper-connection makes of its 2 n + n^2 raw values a row -- the read weights,
the write weights and the balanced mixing matrix (softmax, then alternating row / column normalisation) -- in one launch instead of some ninety."""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

_HC = _HOLD = _FETCH = None
#: the router and the norm of a round in kernels of their own once those have been checked (deepseek_v41_small.of); None = through Triton. What they do not take goes there as well
SMALL = None


def on(t: torch.Tensor) -> bool:
    return bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1"


_LATER = None


def _later_kernel():
    global _LATER
    if _LATER is not None:
        return _LATER
    import triton
    import triton.language as tl

    @triton.jit
    def _later(expect_ptr, word_addr_ptr, count_ptr):
        word = tl.load(word_addr_ptr).to(tl.pointer_type(tl.int64))
        other = (tl.load(word + 1, volatile=True) > tl.load(expect_ptr)).to(tl.int32)
        tl.atomic_add(count_ptr + 1, other)
        tl.atomic_add(count_ptr + 2, other)

    _LATER = _later
    return _LATER


def later(expect: torch.Tensor, words: torch.Tensor, count: torch.Tensor) -> None:
    """``count`` int32 [3]: one more in the last two if the host has begun to lay the rows of a later round than ``expect`` int64 [1]; ``words`` int64 [1] = the address of the host's words, the second one
    names that round (``deepseek_v41_step.Gate``)."""
    _later_kernel()[(1,)](expect, words, count, num_warps=1)


def _late_kernels():
    global _HOLD, _FETCH
    if _HOLD is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _hold(number_ptr, late_ptr, word_addr_ptr, count_ptr, LOOKS: tl.constexpr):
            number = tl.load(number_ptr)
            asks = tl.load(late_ptr) == number
            word = tl.load(word_addr_ptr).to(tl.pointer_type(tl.int64))
            done = tl.load(word, volatile=True)
            looks = (number * 0).to(tl.int32)                 # (a scalar tensor: the loop carries it)
            while asks & (done < number) & (looks < LOOKS):
                done = tl.load(word, volatile=True)
                looks += 1
            tl.atomic_add(count_ptr, (asks & (done >= number)).to(tl.int32))
            tl.atomic_add(count_ptr + 1, (asks & (done < number)).to(tl.int32))

        @triton.jit
        def _fetch(card, host, late, last, BLOCK: tl.constexpr):
            at, number = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), tl.load(card + last)
            here = (at < last) & (tl.load(late) == number) & (tl.load(host + last, volatile=True) == number)
            tl.store(card + at, tl.load(host + at, mask=here, other=0), mask=here)

        _HOLD, _FETCH = _hold, _fetch
    return _HOLD, _FETCH


def hold(number: torch.Tensor, late: torch.Tensor, word: torch.Tensor, count: torch.Tensor, looks: int) -> None:
    """Goes by where the two int64 [1] differ. Else it looks at the host's int64 at the address ``word`` int64 [1] until that has come to ``number``, ``looks`` times at the most; ``count`` int32 [3]: one more in its first if so, else in its
    second (``deepseek_v41_words.Words``)."""
    _late_kernels()[0][(1,)](number, late, word, count, LOOKS=looks, num_warps=1)


def fetch(card: torch.Tensor, host: torch.Tensor, late: torch.Tensor) -> None:
    """``card`` int64 [n] = ``host`` (memory of the host's the card reads where it lies) if both end with the number ``late`` int64 [1], else it stays as it is (``deepseek_v41_words.Words``)."""
    last = int(card.shape[0]) - 1
    _late_kernels()[1][(-(-last // 64),)](card, host, late, last, BLOCK=64)


def _hc_kernel():
    global _HC
    if _HC is not None:
        return _HC
    import triton
    import triton.language as tl

    @triton.jit
    def _hc_mix(m_ptr, s_ptr, b_ptr, pre_ptr, post_ptr, comb_ptr, rows, eps, N: tl.constexpr, ITERS: tl.constexpr, BT: tl.constexpr):
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        ok = t < rows
        W: tl.constexpr = N * (N + 2)
        k = tl.arange(0, N)
        s0, s1, s2 = tl.load(s_ptr), tl.load(s_ptr + 1), tl.load(s_ptr + 2)
        x = tl.load(m_ptr + t[:, None] * W + k[None, :], mask=ok[:, None], other=0.0) * s0 + tl.load(b_ptr + k)[None, :]
        tl.store(pre_ptr + t[:, None] * N + k[None, :], 1.0 / (1.0 + tl.exp(-x)) + eps, mask=ok[:, None])
        x = tl.load(m_ptr + t[:, None] * W + N + k[None, :], mask=ok[:, None], other=0.0) * s1 + tl.load(b_ptr + N + k)[None, :]
        tl.store(post_ptr + t[:, None] * N + k[None, :], 2.0 / (1.0 + tl.exp(-x)), mask=ok[:, None])
        ij = k[:, None] * N + k[None, :]
        a = tl.load(m_ptr + t[:, None, None] * W + 2 * N + ij[None, :, :], mask=ok[:, None, None], other=0.0) * s2 + tl.load(b_ptr + 2 * N + ij)[None, :, :]
        a = tl.exp(a - tl.max(a, axis=2)[:, :, None])
        a = a / tl.sum(a, axis=2)[:, :, None] + eps
        a = a / (tl.sum(a, axis=1)[:, None, :] + eps)
        for _ in range(ITERS - 1):
            a = a / (tl.sum(a, axis=2)[:, :, None] + eps)
            a = a / (tl.sum(a, axis=1)[:, None, :] + eps)
        tl.store(comb_ptr + t[:, None, None] * N * N + ij[None, :, :], a, mask=ok[:, None, None])

    _HC = _hc_mix
    return _HC


def hc_mix(m: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, n: int, iters: int, eps: float, out=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``m`` fp32 [T, 2 n + n^2] -> (pre [T, n], post [T, n], comb [T, n, n]); ``out`` = where they go."""
    T, BT = int(m.shape[0]), 1 if int(m.shape[0]) == 1 else 16
    pre, post, comb = out or (torch.empty(s, dtype=torch.float32, device=m.device) for s in ((T, n), (T, n), (T, n, n)))
    _hc_kernel()[((T + BT - 1) // BT,)](m.contiguous(), scale.contiguous(), base.contiguous(), pre, post, comb, T, float(eps), N=n, ITERS=int(iters), BT=BT, num_warps=1)
    return pre, post, comb


_ROW = None


def _row_kernel():
    global _ROW
    if _ROW is not None:
        return _ROW
    import triton
    import triton.language as tl

    @triton.jit
    def _row(x_ptr, w_ptr, c_ptr, s_ptr, out_ptr, sx, eps, sign, PER: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RMS: tl.constexpr, QUANT: tl.constexpr):
        row = tl.program_id(0)
        P: tl.constexpr = D // 2                                         # the row as neighbouring pairs; the first ``first`` are not turned
        first: tl.constexpr = (D - R) // 2
        k = tl.arange(0, P)
        a = tl.load(x_ptr + row * sx + 2 * k).to(tl.float32)
        b = tl.load(x_ptr + row * sx + 2 * k + 1).to(tl.float32)
        if RMS:
            n = 1.0 / tl.sqrt((tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / D + eps)
            a = a * n * tl.load(w_ptr + 2 * k)
            b = b * n * tl.load(w_ptr + 2 * k + 1)
        if R > 0:
            on_ = k >= first
            at = (row // PER) * (R // 2) + k - first
            c = tl.load(c_ptr + at, mask=on_, other=1.0)
            s = tl.load(s_ptr + at, mask=on_, other=0.0) * sign
            t = a * c - b * s
            b = a * s + b * c
            a = t
        if QUANT:                                                        # fp8 e4m3 values, one power of two a 32 values (quant_e4m3)
            a2, b2 = tl.reshape(a, [P // 16, 16]), tl.reshape(b, [P // 16, 16])
            m = tl.maximum(tl.max(tl.abs(a2), axis=1), tl.max(tl.abs(b2), axis=1))
            m = tl.maximum(m, 1e-4) / 448.0
            i = m.to(tl.int32, bitcast=True)
            e = (i >> 23) + tl.where((i & 0x7FFFFF) != 0, 1, 0)
            up, down = (e << 23).to(tl.float32, bitcast=True)[:, None], ((254 - e) << 23).to(tl.float32, bitcast=True)[:, None]

            v = tl.minimum(tl.maximum(a2 * down, -448.0), 448.0)
            g = tl.maximum((v.to(tl.int32, bitcast=True) >> 23) & 0xFF, 121) - 3                 # the grid: 3 bits below the value's own, 2^-9 at the least
            q = v * ((254 - g) << 23).to(tl.float32, bitcast=True)
            q = tl.where(q >= 0, (q + 8388608.0) - 8388608.0, (q - 8388608.0) + 8388608.0)     # to the nearest, ties to even
            a = tl.reshape(q * (g << 23).to(tl.float32, bitcast=True) * up, [P])
            v = tl.minimum(tl.maximum(b2 * down, -448.0), 448.0)
            g = tl.maximum((v.to(tl.int32, bitcast=True) >> 23) & 0xFF, 121) - 3
            q = v * ((254 - g) << 23).to(tl.float32, bitcast=True)
            q = tl.where(q >= 0, (q + 8388608.0) - 8388608.0, (q - 8388608.0) + 8388608.0)
            b = tl.reshape(q * (g << 23).to(tl.float32, bitcast=True) * up, [P])
        tl.store(out_ptr + row * D + 2 * k, a)
        tl.store(out_ptr + row * D + 2 * k + 1, b)

    _ROW = _row
    return _ROW


def rows(x: torch.Tensor, weight=None, eps: float = 0.0, turn=None, rope_dim: int = 0, per: int = 1, back: bool = False, quant: bool = False) -> torch.Tensor:
    """Row by row of ``x`` [n, D], D a power of two: RMS norm times ``weight`` (None = no norm), the last ``rope_dim`` values turned by ``turn`` = (cos, sin)
    [n / per, rope_dim / 2] (``per`` neighbouring rows share an angle, ``back`` = the other way), and the e4m3 rounding -> fp32 [n, D]."""
    n, d = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((n, d), dtype=torch.float32, device=x.device)
    none = out if weight is None else weight
    c, s = (out, out) if turn is None else (turn[0].contiguous(), turn[1].contiguous())
    _row_kernel()[(n,)](x, none, c, s, out, int(x.stride(0)), float(eps), -1.0 if back else 1.0, PER=int(per), D=d, R=0 if turn is None else int(rope_dim),
                        RMS=weight is not None, QUANT=bool(quant), num_warps=4 if d >= 512 else 1)
    return out


_READ = _MIX_IN = _WRITE = _ROUTE = _ACT = _PROBS = None


def _more():
    """The kernels of a block's small arithmetic, compiled at first use."""
    global _READ, _MIX_IN, _WRITE, _ROUTE, _ACT, _PROBS
    if _READ is not None:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def _read(h_ptr, p_ptr, w_ptr, o32_ptr, o16_ptr, eps, D: tl.constexpr, N: tl.constexpr, B: tl.constexpr, F32: tl.constexpr):
        # sum_i pre_i h_i, RMS norm, weight -> fp16 (what the packed products read) and, where asked for, fp32
        t = tl.program_id(0)
        k = tl.arange(0, B)
        sq = 0.0
        for a in range(0, D, B):
            m = a + k < D
            y = tl.zeros([B], tl.float32)
            for i in tl.static_range(N):
                y += (tl.load(p_ptr + t * N + i) if N > 1 else 1.0) * tl.load(h_ptr + (t * N + i) * D + a + k, mask=m, other=0.0)
            sq += tl.sum(y * y, axis=0)
        f = 1.0 / tl.sqrt(sq / D + eps)
        for a in range(0, D, B):
            m = a + k < D
            y = tl.zeros([B], tl.float32)
            for i in tl.static_range(N):
                y += (tl.load(p_ptr + t * N + i) if N > 1 else 1.0) * tl.load(h_ptr + (t * N + i) * D + a + k, mask=m, other=0.0)
            y = y * f * tl.load(w_ptr + a + k, mask=m, other=0.0)
            tl.store(o16_ptr + t * D + a + k, y.to(tl.float16), mask=m)
            if F32:
                tl.store(o32_ptr + t * D + a + k, y, mask=m)

    @triton.jit
    def _mix_in(h_ptr, f_ptr, o_ptr, eps, W: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
        # (h . fn_r) / rms(h), one program a (token, r)
        t, r = tl.program_id(0), tl.program_id(1)
        k = tl.arange(0, B)
        dot, sq = 0.0, 0.0
        for a in range(0, D, B):
            m = a + k < D
            y = tl.load(h_ptr + t * D + a + k, mask=m, other=0.0)
            dot += tl.sum(y * tl.load(f_ptr + r * D + a + k, mask=m, other=0.0), axis=0)
            sq += tl.sum(y * y, axis=0)
        tl.store(o_ptr + t * W + r, dot / tl.sqrt(sq / D + eps))

    @triton.jit
    def _write(h_ptr, x_ptr, q_ptr, c_ptr, o_ptr, D: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
        # o_j = post_j x + sum_i comb_ij h_i
        t = tl.program_id(0)
        k = tl.program_id(1) * B + tl.arange(0, B)
        m = k < D
        n = tl.arange(0, N)
        h = tl.load(h_ptr + (t * N + n[:, None]) * D + k[None, :], mask=m[None, :], other=0.0)
        x = tl.load(x_ptr + t * D + k, mask=m, other=0.0)
        c = tl.load(c_ptr + t * N * N + n[:, None] * N + n[None, :])
        q = tl.load(q_ptr + t * N + n)
        y = tl.sum(c[:, :, None] * h[:, None, :], axis=0) + q[:, None] * x[None, :]
        tl.store(o_ptr + (t * N + n[:, None]) * D + k[None, :], y, mask=m[None, :])

    @triton.jit
    def _route(s_ptr, b_ptr, i_ptr, w_ptr, scale, E: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
        # sqrt(softplus(s)), the K best with the bias, weights without it
        t = tl.program_id(0)
        e = tl.arange(0, B)
        m = e < E
        x = tl.load(s_ptr + t * E + e, mask=m, other=0.0)
        p = tl.sqrt(tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x))))
        key = tl.where(m, p + tl.load(b_ptr + e, mask=m, other=0.0), -1.0e30)
        tot = 0.0
        for j in tl.static_range(K):
            at = tl.argmax(key, axis=0)
            v = tl.sum(tl.where(e == at, p, 0.0), axis=0)
            tot += v
            tl.store(i_ptr + t * K + j, at.to(tl.int64))
            tl.store(w_ptr + t * K + j, v)
            key = tl.where(e == at, -1.0e30, key)
        j = tl.arange(0, 8)
        w = tl.load(w_ptr + t * K + j, mask=j < K, other=0.0)
        tl.store(w_ptr + t * K + j, w / (tot + 1e-20) * scale, mask=j < K)

    @triton.jit
    def _act(g_ptr, u_ptr, o_ptr, n, lim, B: tl.constexpr):
        k = tl.program_id(0) * B + tl.arange(0, B)
        m = k < n
        g = tl.minimum(tl.load(g_ptr + k, mask=m, other=0.0), lim)
        u = tl.minimum(tl.maximum(tl.load(u_ptr + k, mask=m, other=0.0), -lim), lim)
        tl.store(o_ptr + k, (g / (1.0 + tl.exp(-g)) * u).to(tl.float16), mask=m)

    @triton.jit
    def _probs(a_ptr, b_ptr, pos_ptr, pick_ptr, seen_ptr, sink_ptr, scale, ring, window, own_pos, near, own, H: tl.constexpr, OWN: tl.constexpr, BN: tl.constexpr, BO: tl.constexpr):
        # softmax over the shared rows (a ring by position; TAIL rows behind it are always seen), the token's own rows and the sink; in place. The row
        # counts are no constants of the kernel: a prompt's pieces have many, each would be compiled
        t, h = tl.program_id(0), tl.program_id(1)
        pos = tl.load(pos_ptr + t * own_pos)
        n = tl.arange(0, BN)
        age = pos - n
        age = age - (age // ring) * ring
        age = tl.where(age < 0, age + ring, age)
        seen = (n < near) & (((n < ring) & (age < window) & (age <= pos)) | (n >= ring))
        a = tl.load(a_ptr + (t * H + h) * near + n, mask=n < near, other=0.0)
        a = tl.where(seen, a * scale, -float("inf"))
        s = tl.load(sink_ptr + h)
        top = tl.maximum(tl.max(a, axis=0), s)
        if OWN:
            o = tl.arange(0, BO)
            ok = o < own
            b = tl.load(b_ptr + (t * H + h) * own + o, mask=ok, other=0.0)
            ok = ok & (tl.load(pick_ptr + t * own + o, mask=ok, other=0) < tl.load(seen_ptr + t))
            b = tl.where(ok, b * scale, -float("inf"))
            top = tl.maximum(top, tl.max(b, axis=0))
        a = tl.exp(a - top)
        tot = tl.sum(a, axis=0) + tl.exp(s - top)
        if OWN:
            b = tl.exp(b - top)
            tot += tl.sum(b, axis=0)
            tl.store(b_ptr + (t * H + h) * own + o, b / tot, mask=o < own)
        tl.store(a_ptr + (t * H + h) * near + n, a / tot, mask=n < near)

    _READ, _MIX_IN, _WRITE, _ROUTE, _ACT, _PROBS = _read, _mix_in, _write, _route, _act, _probs


def _up(n: int) -> int:
    import triton

    return max(16, triton.next_power_of_2(int(n)))


def read_rms(h: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float, fp32: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """``rms(sum_i pre_i h_i) * weight`` of the streams ``h`` fp32 [T, n, D] -> (fp32 or None, fp16) [T, D]."""
    _more()
    T, n, d = (int(x) for x in h.shape)
    o16 = torch.empty((T, d), dtype=torch.float16, device=h.device)
    o32 = torch.empty((T, d), dtype=torch.float32, device=h.device) if fp32 else None
    _READ[(T,)](h.contiguous(), pre.contiguous(), weight.contiguous(), o16 if o32 is None else o32, o16, float(eps), D=d, N=n, B=2048 if d >= 2048 else 512 if d >= 512 else _up(d), F32=fp32, num_warps=16 if d >= 2048 else 4)
    return o32, o16


def rms16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms(x) * weight`` of rows [T, D] in fp16, as the packed products read them."""
    got = None if SMALL is None or not x.is_cuda else SMALL.norm(x, weight, eps)
    if got is not None:
        return got
    return read_rms(x[:, None], x, weight, eps, fp32=False)[1]


def mix_in(h: torch.Tensor, fn: torch.Tensor, eps: float, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``(h @ fn^T) / rms(h)`` of the flat streams [T, D] and ``fn`` [w, D] -> [T, w], in ``out`` if there is one."""
    _more()
    T, d, w = int(h.shape[0]), int(fn.shape[1]), int(fn.shape[0])
    out = torch.empty((T, w), dtype=torch.float32, device=h.device) if out is None else out
    _MIX_IN[(T, w)](h.contiguous(), fn.contiguous(), out, float(eps), W=w, D=d, B=2048 if d >= 2048 else 512 if d >= 512 else _up(d), num_warps=8 if d >= 2048 else 4)
    return out


def mixes(h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, n: int, iters: int, eps: float, floor: float, between: Optional[torch.Tensor] = None, out=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`hc_mix` of :func:`mix_in` of the flat streams ``h`` [T, n D]. ``between`` = room for :func:`room_between` values fp32, what stands between the two launches; ``out`` = where the answers go."""
    T = int(h.shape[0])
    between = torch.empty(room_between(T, n), dtype=torch.float32, device=h.device) if between is None else between
    if SMALL is not None and h.is_cuda and n == 4 and SMALL.folds(h, fn):
        got = out or tuple(torch.empty(s, dtype=torch.float32, device=h.device) for s in ((T, n), (T, n), (T, n, n)))
        if SMALL.mixes(h, fn, scale, base, iters, eps, floor, between, got):
            return got
    return hc_mix(mix_in(h, fn, eps, out=between[: T * n * (n + 2)].view(T, -1)), scale, base, n, iters, floor, out=out)


def room_between(T: int, n: int) -> int:
    return T * n * (n * (n + 2) + 1)


def write(x: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """``post_j x + sum_i comb_ij h_i`` [T, n, D]."""
    _more()
    T, n, d = (int(v) for v in h.shape)
    out, B = torch.empty_like(h), 256 if d >= 256 else _up(d)
    _WRITE[(T, -(-d // B))](h.contiguous(), x.contiguous(), post.contiguous(), comb.contiguous(), out, D=d, N=n, B=B, num_warps=4)
    return out


def route(scores: torch.Tensor, bias: torch.Tensor, k: int, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The experts and weights of ``scores`` [T, E] (``V41Text.route``), the best first."""
    got = None if SMALL is None or not scores.is_cuda else SMALL.pick(scores, bias, int(k), scale)
    if got is not None:
        return got
    _more()
    T, e = int(scores.shape[0]), int(scores.shape[1])
    ids = torch.empty((T, k), dtype=torch.int64, device=scores.device)
    w = torch.empty((T, k), dtype=torch.float32, device=scores.device)
    _ROUTE[(T,)](scores.contiguous(), bias.contiguous(), ids, w, float(scale), E=e, K=int(k), B=_up(e), num_warps=4)
    return ids, w


def gated(g: torch.Tensor, u: torch.Tensor, limit: float) -> torch.Tensor:
    """``silu(min(g, limit)) * clamp(u, limit)`` fp16."""
    _more()
    out, n = torch.empty(g.shape, dtype=torch.float16, device=g.device), int(g.numel())
    _ACT[(-(-n // 512),)](g.contiguous(), u.contiguous(), out, n, float(limit), B=512, num_warps=4)
    return out


def probs(near: torch.Tensor, own, pos: torch.Tensor, pick, seen, sink: torch.Tensor, scale: float, window: int, tail: int = 0, one_pos: bool = False) -> None:
    """Softmax in place of ``near`` [T, H, n] (rows of the ring, then ``tail`` rows everybody sees) and ``own`` [T, H, k] (rows ``pick`` >= ``seen`` = none) with
    the head's sink. ``one_pos`` = every token looks at the ring from ``pos`` [1]."""
    _more()
    T, H, n = (int(v) for v in near.shape)
    k = 0 if own is None else int(own.shape[2])
    if not near.is_contiguous() or (k and not own.is_contiguous()):
        raise ValueError("probs writes in place: the scores have to lie in one piece")
    pick, seen, sink = None if pick is None else pick.contiguous(), None if seen is None else seen.contiguous(), sink.contiguous()
    _PROBS[(T, H)](near, near if own is None else own, pos.contiguous(), pos if own is None else pick, pos if own is None else seen, sink, float(scale), n - int(tail), int(window),
                   0 if one_pos else 1, n, k, H=H, OWN=k > 0, BN=_up(n), BO=_up(max(k, 1)), num_warps=4)


_TAKE = None


def _take_kernel():
    global _TAKE
    if _TAKE is not None:
        return _TAKE
    import triton
    import triton.language as tl

    @triton.jit
    def _take(t_ptr, i_ptr, o_ptr, most, W: tl.constexpr, R: tl.constexpr, BLK: tl.constexpr, NB: tl.constexpr):
        # row i of the packed table: W / 2 bytes of two e2m1 codes each, then an e4m3 scale per BLK values
        n = tl.program_id(0)
        i = tl.load(i_ptr + n).to(tl.int64)
        i = tl.minimum(tl.maximum(i, 0), most)
        b, k = tl.arange(0, NB), tl.arange(0, BLK // 2)
        s = tl.load(t_ptr + i * R + W // 2 + b).to(tl.int32)
        e, m = (s >> 3) & 15, (s & 7).to(tl.float32)
        scale = tl.where(e == 0, m * 0.001953125, (8.0 + m) * ((e + 117) << 23).to(tl.float32, bitcast=True))     # 2^-9 | 2^(e - 10)
        scale = tl.where(s > 127, -scale, scale)[:, None]
        two = tl.load(t_ptr + i * R + b[:, None] * (BLK // 2) + k[None, :]).to(tl.int32)
        for h in tl.static_range(2):
            c = (two >> (4 * h)) & 15
            g = c & 7
            v = tl.where(g < 2, g.to(tl.float32) * 0.5, (2 + (g & 1)).to(tl.float32) * (((g >> 1) + 125) << 23).to(tl.float32, bitcast=True))
            v = tl.where(c > 7, -v, v) * scale
            tl.store(o_ptr + n * W + b[:, None] * BLK + 2 * k[None, :] + h, v)

    _TAKE = _take
    return _TAKE


def take(table: torch.Tensor, rows: torch.Tensor, block: int) -> torch.Tensor:
    """fp32 [*rows.shape, W] of the packed rows ``rows`` of ``table`` uint8 [n, W / 2 + W / block] (``deepseek_v41.pack_rows``); a number outside the table takes its nearest row."""
    r = int(table.shape[1])
    w = r * 2 * block // (block + 2)
    out = torch.empty((*rows.shape, w), dtype=torch.float32, device=table.device)
    _take_kernel()[(int(rows.numel()),)](table, rows.contiguous(), out, int(table.shape[0]) - 1, W=w, R=r, BLK=int(block), NB=w // block, num_warps=2)
    return out


_MATCH = _GATHER = _SCORE = None


def _wide():
    """The products of a round's few rows with matrices of hundreds of rows. cublas takes 4 to 5 us for one row and 18 to 24 for three (recorded, 5090): fp32 products of some
    rows and batched ones have no quick way there. The compute is a tenth of that."""
    global _MATCH, _GATHER, _SCORE
    if _MATCH is not None:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def _match(q_ptr, k_ptr, o_ptr, n, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
        # o[t, h, r] = q[t, h] . k[t, r]
        t, h, r = tl.program_id(0), tl.program_id(1) * BH + tl.arange(0, BH), tl.program_id(2) * BK + tl.arange(0, BK)
        d = tl.arange(0, BD)
        acc = tl.zeros((BH, BK), dtype=tl.float32)
        for a in tl.static_range(0, D, BD):
            x = tl.load(q_ptr + (t * H + h[:, None]) * D + a + d[None, :], mask=h[:, None] < H, other=0.0).to(tl.float16)
            y = tl.load(k_ptr + (t * n + r[None, :]) * D + a + d[:, None], mask=r[None, :] < n, other=0.0).to(tl.float16)
            acc = tl.dot(x, y, acc)
        tl.store(o_ptr + (t * H + h[:, None]) * n + r[None, :], acc, mask=(h[:, None] < H) & (r[None, :] < n))

    @triton.jit
    def _gather(p_ptr, k_ptr, o_ptr, n, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, NB: tl.constexpr):
        # o[t, h] += sum_r p[t, h, r] k[t, r]; the weights are below one: scaled into fp16's range and back
        t, h, d = tl.program_id(0), tl.program_id(1) * BH + tl.arange(0, BH), tl.program_id(2) * BD + tl.arange(0, BD)
        r = tl.arange(0, BK)
        acc = tl.zeros((BH, BD), dtype=tl.float32)
        for b in tl.static_range(0, NB):
            at = b * BK + r
            x = tl.load(p_ptr + (t * H + h[:, None]) * n + at[None, :], mask=(h[:, None] < H) & (at[None, :] < n), other=0.0)
            y = tl.load(k_ptr + (t * n + at[:, None]) * D + d[None, :], mask=at[:, None] < n, other=0.0).to(tl.float16)
            acc = tl.dot((x * 1024.0).to(tl.float16), y, acc)
        z = o_ptr + (t * H + h[:, None]) * D + d[None, :]
        tl.store(z, tl.load(z, mask=h[:, None] < H, other=0.0) + acc * 0.0009765625, mask=h[:, None] < H)

    @triton.jit
    def _score(x_ptr, w_ptr, o_ptr, E: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
        # o[t, e] = x[t] . w[e]
        t, e = tl.program_id(0), tl.program_id(1)
        k, s = tl.arange(0, B), 0.0
        for a in tl.static_range(0, D, B):
            m = a + k < D
            s += tl.sum(tl.load(x_ptr + t * D + a + k, mask=m, other=0.0) * tl.load(w_ptr + e * D + a + k, mask=m, other=0.0).to(tl.float32), axis=0)
        tl.store(o_ptr + t * E + e, s)

    _MATCH, _GATHER, _SCORE = _match, _gather, _score


def match(q: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """``q @ own^T`` token by token: [T, H, D], [T, n, D] -> fp32 [T, H, n] (the factors rounded to fp16; the rows ``own`` are 4-bit values with a scale, which it holds)."""
    _wide()
    T, H, D, n = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(own.shape[1])
    out, BH, BD = torch.empty((T, H, n), dtype=torch.float32, device=q.device), 32 if H >= 32 else 16, min(128, _up(D))
    _MATCH[(T, -(-H // BH), -(-n // 128))](q.contiguous(), own.contiguous(), out, n, H=H, D=D, BH=BH, BK=128, BD=BD, num_warps=4)
    return out


def gather(o: torch.Tensor, p: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """``o += p @ own`` token by token: fp32 [T, H, D], weights in [0, 1] [T, H, n], rows [T, n, D]; -> ``o``."""
    _wide()
    T, H, D, n = int(o.shape[0]), int(o.shape[1]), int(o.shape[2]), int(own.shape[1])
    if not o.is_contiguous():
        raise ValueError("gather writes in place: the sums have to lie in one piece")
    BH, BD = 32 if H >= 32 else 16, min(128, _up(D))
    _GATHER[(T, -(-H // BH), -(-D // BD))](p.contiguous(), own.contiguous(), o, n, H=H, D=D, BH=BH, BK=64, BD=BD, NB=max(1, -(-_up(n) // 64)), num_warps=4)
    return o


def score(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w^T`` fp32 [T, E] of rows [T, D] and a router's matrix [E, D], in fp32 or fp16."""
    got = None if SMALL is None or not x.is_cuda else SMALL.scores(x, w)
    if got is not None:
        return got
    _wide()
    T, E, D = int(x.shape[0]), int(w.shape[0]), int(w.shape[1])
    out = torch.empty((T, E), dtype=torch.float32, device=x.device)
    _SCORE[(T, E)](x.contiguous(), w.contiguous(), out, E=E, D=D, B=1024 if D >= 1024 else _up(D), num_warps=4)
    return out



#: heads, picked rows and window rows of one tile, warps, stages (ExLlamaV3's are 32, 32, 16, 4, 3). On the 5090 (1 024 tokens, 64 heads x 512, 512 picks), ms without and with picks:
#: 16 16 16 4 1 = 0.30 / 1.51 | 16 32 32 4 2 = 0.30 / 1.60 | 16 32 32 4 1 = 0.31 / 1.65 | 16 32 16 4 2 = 0.29 / 1.69 | 32 16 16 4 1 = 0.34 / 2.67; 32 32 32 8 3 asks for 160 KiB of a program's
#: shared memory, the card has 99
ATTEND_TILE = (16, 16, 16, 4, 1)


def attend(q: torch.Tensor, turn: Tuple[torch.Tensor, torch.Tensor], rope_dim: int, near: torch.Tensor, first: int, sink: torch.Tensor, scale: float, window: int, groups: int,
           table=None, pick=None, seen=None, block: int = 16, tile=None) -> torch.Tensor:
    """fp16 [groups, T, H / groups x D]: attention of the queries ``q`` [T, H, D] (as the packed product made them, not turned yet), token t's own raw row being row ``first`` + t of ``near``
    [n, D] (K = V; it looks back ``window`` rows of them), over its picked rows ``pick`` [T, k] of the packed ``table`` too (-1 or >= ``seen`` [T] = none), with the heads' sinks; turned back
    by the token's angles ``turn`` = (cos, sin) [T, rope_dim / 2] and rounded as ``deepseek_v41.quant_e4m3`` does. One launch: Basalt's kernel (deepseek_v41_prompt_attn) where it serves, else, or with a
    ``tile`` named, Triton's (deepseek_v41_attend); a table's row has to be whole words long."""
    if tile is None:
        from flliper.srt.models import deepseek_v41_prompt_attn

        got = deepseek_v41_prompt_attn.attend(q, turn, rope_dim, near, first, sink, scale, window, groups, table, pick, seen, block)
        if got is not None:
            return got
    from flliper.srt.models.deepseek_v41_attend import attend as kernel

    T, H, D = (int(v) for v in q.shape)
    BH, BN, BW, warps, stages = tile or ATTEND_TILE
    if H < BH:
        BH = max(16, _up(H))
    out = torch.empty((groups, T, H // groups * D), dtype=torch.float16, device=q.device)
    own = 0 if pick is None else int(pick.shape[1])
    # rows and queries in fp16 whoever calls: another type is another kernel. A prompt under 512 tokens has its queries from the packed product in fp32, so the request behind a start compiled a pair of its
    # own and the first long prompt waited 2.3 s for the other; raw rows in fp32 want half as much shared memory again
    q, kv, (c, s) = q.to(torch.float16).contiguous(), near.to(torch.float16).contiguous(), (v.contiguous() for v in turn)
    rows = (table.view(torch.int32), pick.contiguous(), seen.contiguous()) if own else (kv, kv, kv)          # (no picks: any pointer, nobody reads it)
    kernel[(T * (-(-H // BH)),)](q, c, s, kv, *rows, sink.contiguous(), out, int(first), own, T, float(scale) * 1.4426950408889634, int(window), H=H, D=D, TURN=int(rope_dim),
                                 G=H // groups, R=int(table.shape[1]) // 4 if own else 1, BLK=int(block), BH=BH, BN=BN, BW=BW, OWN=own > 0, num_warps=warps, num_stages=stages)
    return out


class Hyper:
    """A sublayer's hyper-connection over many rows through ExLlamaV3's own launches (1.7.5, MIT; exllamav3_ext/hc_mix.cu, ``hc_mix_carry`` = the form of DeepSeek-V4.1: a sublayer reads the
    streams with the weights the one before it left). As torch wrote it they went through the card some fifteen times a sublayer, four streams of fp32 each time; here three times."""

    def __init__(self, ext):
        self.ext = ext

    def mix(self, h: torch.Tensor, pre: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, c) -> Tuple[torch.Tensor, ...]:
        """Of the streams ``h`` fp32 [T, n, D]: (their sum by ``pre`` [T, n] in fp32 = what the sublayer reads before its norm, the read weights for the next sublayer, the write weights, the
        mixing matrix)."""
        T, n, d = (int(v) for v in h.shape)
        x, own, post, comb, part = (torch.empty(s, dtype=torch.float32, device=h.device) for s in ((T, d), (T, n), (T, n), (T, n, n), (T, self.ext.hc_mix_num_chunks(T, n * d), n * (n + 2) + 1)))
        self.ext.hc_mix_carry(h, fn.contiguous(), base.contiguous(), scale.contiguous(), c.eps, c.hc_eps, c.hc_iters, part, post, comb, x, pre.contiguous(), own)
        return x, own, post, comb

    def write(self, h: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> None:
        """``h`` = ``post_j y + sum_i comb_ij h_i``, in place."""
        self.ext.hc_apply(h, y.contiguous(), post, comb, None, None)


_HYPER = False


def hyper():
    """The process's :class:`Hyper`; None = the installed exllamav3_ext has no such launches (named once)."""
    global _HYPER
    if _HYPER is False:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        try:
            ext = exl3_cuda.ext()
            lack = ", ".join(n for n in ("hc_mix_num_chunks", "hc_mix_carry", "hc_apply") if not callable(getattr(ext, n, None)))
        except Exception as exc:  # noqa: BLE001 -- the torch forms serve
            ext, lack = None, f"itself ({type(exc).__name__})"
        if lack:
            logging.getLogger(__name__).warning("DS41 prompts: exllamav3_ext lacks %s, the hyper-connections run as torch wrote them", lack)
        _HYPER = None if lack else Hyper(ext)
    return _HYPER


def streams(device, wait: bool = False):
    """A prompt's hyper-connections over streams in fp16 (:class:`deepseek_v41_streams.Streams`), or None: they go through fp32 (:class:`Hyper`)."""
    from flliper.srt.models import deepseek_v41_streams

    return deepseek_v41_streams.of(device, wait)


def equip(text, dense) -> None:
    """A stage's text on whatever card: ``dense`` (``expfmt/kernel_impl/exl3_dense.PackedDense``) multiplies by its packed matrices. The router's product goes through the tensor cores, rows and matrix in fp16 (as the
    checkpoint has the matrix), sums in fp32: in fp32 throughout it took 1.1 ms of 4 096 rows on a 3080 and 1.2 on a V100, a sixth of that. On a V100 the pick is one launch, too (torch's topk of 384 values takes
    2.8 us a row there, on a 3080 0.1)."""
    from flliper.srt.expfmt.kernel_impl import exl3_sm70

    text.lin, text.unpacked, text.product = dense.lin, dense.unpacked, dense.product
    if text.device.type != "cuda":
        return
    c, ext = text.cfg, dense.ext

    def route(l: int, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if image is not None:                                                # (a stage has the text's bias alone: wrong experts, and nothing would say so)
            raise RuntimeError(f"DeepSeek-V4.1: block {l} of a stage is asked for the experts of an image's tokens, their bias is not on this card")
        p = f"layers.{l}.ffn.gate."
        s = torch.empty((int(x.shape[0]), c.experts), dtype=torch.float32, device=x.device)
        ext.hgemm_recon(x.to(torch.float16).contiguous(), text.get(p + "weight").to(torch.float16).T.contiguous(), s)
        if isinstance(ext, exl3_sm70.Ext):
            return ext.route(s, text.get(p + "bias"), c.top_k, c.route_scale)
        s = torch.nn.functional.softplus(s).sqrt_()                          # (``V41Text.route``)
        ids = (s + text.get(p + "bias")).topk(c.top_k, -1).indices
        w = s.gather(1, ids)
        return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * c.route_scale

    text.route = route
