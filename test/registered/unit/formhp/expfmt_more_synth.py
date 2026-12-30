# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030 test helper: SYNTHETIC checkpoint tensors in every group convention, packed by INDEPENDENT re-statements
of the exporters' own pack code (never through flliper.srt.expfmt), plus the expected fp32 weights computed straight from the
integer codes. Nothing here converts a real model.

Packers re-stated from: compressed-tensors ``pack_to_int32`` (Apache-2.0), AutoAWQ ``WQLinear_GEMM.from_linear`` (MIT),
AutoGPTQ ``QuantLinear.pack`` (MIT), openai/gpt-oss block layout (Apache-2.0).
"""

from __future__ import annotations

import torch

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rand_scales(shape, dtype, g, lo=-6, hi=-2):
    """positive scales of the given dtype (fp16 / bf16 / fp32), log-uniform in [2^lo, 2^hi)"""
    e = torch.rand(shape, generator=g) * (hi - lo) + lo
    return torch.pow(2.0, e).to(dtype)


def ct_pack_to_int32(value_i8: torch.Tensor, num_bits: int, packed_dim: int = 1) -> torch.Tensor:
    """compressed-tensors pack_to_int32: signed int8 values -> + 2^(b-1) -> packed sequentially into int32 along packed_dim."""
    offset = 1 << (num_bits - 1)
    v = (value_i8.to(torch.int32) + offset)
    if packed_dim == 0:
        v = v.t()
    rows, cols = v.shape
    pf = 32 // num_bits
    pad = (-cols) % pf
    if pad:
        v = torch.nn.functional.pad(v, (0, pad))
    v = v.reshape(rows, -1, pf).to(torch.int64)
    packed = torch.zeros(v.shape[:2], dtype=torch.int64)
    for i in range(pf):
        packed |= v[:, :, i] << (num_bits * i)
    packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32)
    return packed.t().contiguous() if packed_dim == 0 else packed.contiguous()


def awq_pack(int_kn: torch.Tensor) -> torch.Tensor:
    """AutoAWQ GEMM: unsigned [A, N] -> int32 [A, N/8], nibble i of word c = column 8c + AWQ_ORDER[i]."""
    a, n = int_kn.shape
    out = torch.zeros(a, n // 8, dtype=torch.int64)
    for col in range(n // 8):
        for i in range(8):
            out[:, col] |= int_kn[:, col * 8 + AWQ_ORDER[i]].to(torch.int64) << (i * 4)
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)


def gptq_pack_rows(int_kn: torch.Tensor, bits: int) -> torch.Tensor:
    """AutoGPTQ QuantLinear.pack (bits 2 / 4 / 8): unsigned [K, N] -> int32 [K*b/32, N] packed along K."""
    k, n = int_kn.shape
    pf = 32 // bits
    out = torch.zeros(k // pf, n, dtype=torch.int64)
    for row in range(k // pf):
        for j in range(pf):
            out[row] |= int_kn[row * pf + j].to(torch.int64) << (bits * j)
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)


def gptq_pack_cols(int_gn: torch.Tensor, bits: int) -> torch.Tensor:
    """AutoGPTQ qzeros: unsigned [G, N] -> int32 [G, N*b/32] packed along N."""
    return gptq_pack_rows(int_gn.t().contiguous(), bits).t().contiguous()


def expand_groups(t_rg: torch.Tensor, cols: int, g_idx=None, group=None, block_rows=1, rows=None):
    """[scale rows, groups] -> [R, C] along the columns' groups (g_idx or c // group) and the rows' blocks."""
    if block_rows > 1:
        t_rg = t_rg.repeat_interleave(block_rows, 0)[:rows]
    gi = g_idx.to(torch.int64) if g_idx is not None else torch.arange(cols) // group
    return t_rg[:, gi]


def expect_int(q_rc, z_rg, s_rg, cols, group, g_idx=None):
    """fp32 (q - z) * s; z_rg None -> scalar handled by caller via z constant."""
    z = expand_groups(z_rg.to(torch.float32), cols, g_idx, group) if torch.is_tensor(z_rg) else float(z_rg)
    s = expand_groups(s_rg.to(torch.float32), cols, g_idx, group)
    return (q_rc.to(torch.float32) - z) * s


def e8m0_f32(u8):
    return torch.pow(2.0, u8.to(torch.float64) - 127).to(torch.float32)


def fp8_bytes(shape, g):
    """random E4M3FN bytes without NaN (0x7f / 0xff)"""
    b = torch.randint(0, 256, shape, generator=g, dtype=torch.int64)
    b = torch.where((b & 0x7F) == 0x7F, b - 1, b)
    return b.to(torch.uint8)


def random_g_idx(cols, group, g):
    """a desc_act g_idx: groups assigned along a random column permutation (group k = columns perm[k*G:(k+1)*G])"""
    perm = torch.randperm(cols, generator=g)
    gi = torch.empty(cols, dtype=torch.int32)
    gi[perm] = (torch.arange(cols, dtype=torch.int32) // group)
    return gi
