# SPDX-License-Identifier: Apache-2.0
"""The launches of ``deepseek_v41_index``: the search through every row and among a token's own blocks, of one conversation and (``_of``) of several in a round.

Third-party projects: ExLlamaV3 1.7.5 (MIT, turboderp), modules/attention_fn/dsa_triton.py ``_dsa_indexer_kernel`` (:func:`every`) and ``_dsa_indexer_fewq_kernel`` (:func:`among`); what is taken and what is ours
stands there.

Imports triton: loaded at the first search. The helpers stand beside the kernels because Triton's interpreter looks for them among the module's names."""

import triton
import triton.language as tl


@triton.jit
def _key(bits):
    """fp16 of an fp8 e5m2 value: its bits are fp16's upper eight."""
    return (bits.to(tl.int32) << 8).to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _sums(q_ptr, w_ptr, k_ptr, t, ok, r, most, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """fp32 [BM, BN]: the tokens ``t`` (``ok``: there is such a one) x the rows ``r``, those below ``most`` loaded; the heads one after the other, their products never written down."""
    d = tl.arange(0, D)
    k = tl.trans(_key(tl.load(k_ptr + r[:, None] * D + d[None, :], mask=(r < most)[:, None], other=0)))
    acc = tl.zeros([BM, BN], tl.float32)
    for h in range(H):
        q = tl.load(q_ptr + (t * H + h)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0)
        w = tl.load(w_ptr + t * H + h, mask=ok, other=0.0)
        acc += tl.maximum(tl.dot(q, k), 0.0) * w[:, None]
    return acc


@triton.jit(do_not_specialize=["T", "n"])
def every(q_ptr, w_ptr, k_ptr, n_ptr, o_ptr, T, n, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """BM tokens x BN neighbouring rows."""
    t = tl.program_id(0) * BM + tl.arange(0, BM)
    r0 = tl.program_id(1).to(tl.int64) * BN
    r = r0 + tl.arange(0, BN)
    ok = t < T
    seen = tl.load(n_ptr + t, mask=ok, other=0).to(tl.int64)
    most = tl.max(seen, axis=0)
    o = o_ptr + t[:, None].to(tl.int64) * n + r[None, :]
    inside = ok[:, None] & (r[None, :] < n)
    if r0 >= most:                                                       # (nobody of the tile sees a row of it)
        tl.store(o, tl.full([BM, BN], -float("inf"), tl.float32), mask=inside)
        return
    acc = _sums(q_ptr, w_ptr, k_ptr, t, ok, r, most, H, D, BM, BN)
    tl.store(o, tl.where(r[None, :] < seen[:, None], acc, -float("inf")), mask=inside)


@triton.jit(do_not_specialize=["T", "n", "step"])
def every_of(q_ptr, w_ptr, k_ptr, n_ptr, u_ptr, o_ptr, T, n, step, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """:func:`every` for a round of at most BM tokens, token t of the conversation ``u``[t], whose keys lie that many times ``step`` bytes behind ``k_ptr``: a program a conversation there may be. One that has
    no token in the round is done with a look at ``u``: there may be no memory where its keys would lie."""
    c = tl.program_id(0)
    t = tl.arange(0, BM)
    r0 = tl.program_id(1).to(tl.int64) * BN
    r = r0 + tl.arange(0, BN)
    ok = (t < T) & (tl.load(u_ptr + t, mask=t < T, other=-1) == c)
    seen = tl.load(n_ptr + t, mask=ok, other=0).to(tl.int64)
    most = tl.max(seen, axis=0)
    o = o_ptr + t[:, None].to(tl.int64) * n + r[None, :]
    inside = ok[:, None] & (r[None, :] < n)
    if r0 >= most:
        tl.store(o, tl.full([BM, BN], -float("inf"), tl.float32), mask=inside)
        return
    acc = _sums(q_ptr, w_ptr, k_ptr + c.to(tl.int64) * step, t, ok, r, most, H, D, BM, BN)
    tl.store(o, tl.where(r[None, :] < seen[:, None], acc, -float("inf")), mask=inside)


@triton.jit
def _own(q_ptr, w_ptr, k_ptr, n_ptr, b_ptr, o_ptr, t, C, H: tl.constexpr, D: tl.constexpr, B: tl.constexpr, BB: tl.constexpr, BH: tl.constexpr):
    """Token ``t`` x BB of its own blocks of B rows; its heads are the product's rows."""
    N: tl.constexpr = BB * B
    g = tl.program_id(1) * BB + tl.arange(0, BB)
    seen = tl.load(n_ptr + t).to(tl.int64)
    b = tl.load(b_ptr + t * C + g, mask=g < C, other=0).to(tl.int64)
    r = tl.reshape(b[:, None] * B + tl.arange(0, B)[None, :], [N])
    mine = tl.reshape((g[:, None] < C) & (tl.arange(0, B)[None, :] >= 0), [N])
    ok = mine & (r < seen)
    h, d = tl.arange(0, BH), tl.arange(0, D)
    q = tl.load(q_ptr + (t * H + h)[:, None] * D + d[None, :], mask=h[:, None] < H, other=0.0)
    w = tl.load(w_ptr + t * H + h, mask=h < H, other=0.0)
    k = tl.trans(_key(tl.load(k_ptr + r[:, None] * D + d[None, :], mask=ok[:, None], other=0)))
    s = tl.sum(tl.maximum(tl.dot(q, k), 0.0) * w[:, None], axis=0)
    tl.store(o_ptr + t.to(tl.int64) * C * B + tl.program_id(1) * N + tl.arange(0, N), tl.where(ok, s, -float("inf")), mask=mine)


@triton.jit(do_not_specialize=["C"])
def among(q_ptr, w_ptr, k_ptr, n_ptr, b_ptr, o_ptr, C, H: tl.constexpr, D: tl.constexpr, B: tl.constexpr, BB: tl.constexpr, BH: tl.constexpr):
    """One token x BB of its own blocks."""
    _own(q_ptr, w_ptr, k_ptr, n_ptr, b_ptr, o_ptr, tl.program_id(0), C, H, D, B, BB, BH)


@triton.jit(do_not_specialize=["C", "step"])
def among_of(q_ptr, w_ptr, k_ptr, n_ptr, u_ptr, b_ptr, o_ptr, C, step, H: tl.constexpr, D: tl.constexpr, B: tl.constexpr, BB: tl.constexpr, BH: tl.constexpr):
    """:func:`among`, the token's keys those of its conversation (:func:`every_of`)."""
    t = tl.program_id(0)
    _own(q_ptr, w_ptr, k_ptr + tl.load(u_ptr + t).to(tl.int64) * step, n_ptr, b_ptr, o_ptr, t, C, H, D, B, BB, BH)
