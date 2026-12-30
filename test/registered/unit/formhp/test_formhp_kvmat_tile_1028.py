# SPDX-License-Identifier: Apache-2.0
"""formhp-hostfill-1028: DFLASH fused KV materialization in fixed row tiles -- the persistent workspace stays <= one tile.

Finding (formb149 2927c84cc, FORMHP-OWED-ALLOC, snapshot formhp-owed-alloc-757.pickle): 776 MiB live in
``fused_kv_materialize.py:379/384/389 _ensure_workspace`` <- ``materialize:430`` <- ``dflash_worker_v2._append_target_hidden_fused``:
the workspace grew only (capacity doubled, sized at the largest prefill chunk) and was never freed -- the chunk room stayed owed.

Checked here (CPU; the Triton norm/RoPE kernel is replaced by a row-wise torch reference -- every output row depends on its
own input row and position only):
* tiled K/V == one-pass K/V, bit for bit, row ranges complete and in order;
* the workspace never exceeds one tile (64 MiB default) however long the context; no doubling past it;
* without a row writer (prefix-valid path) a long context runs on transient buffers, the workspace stays small;
* the tile size follows the 64 MiB budget.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.kernels.ops.speculative import fused_kv_materialize as FKM
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


def _ref_norm_rope(kv, k_norm_weight, eps, cos_sin_cache, positions, num_kv_heads, head_dim, rotary_dim,
                   k_out=None, v_out=None):
    total, n_layers, _ = kv.shape
    kv_size = num_kv_heads * head_dim
    k = kv[:, :, :kv_size].reshape(total, n_layers, num_kv_heads, head_dim).float()
    v = kv[:, :, kv_size:].reshape(total, n_layers, num_kv_heads, head_dim)
    var = k.pow(2).mean(-1, keepdim=True)
    k = k * torch.rsqrt(var + eps.view(1, n_layers, 1, 1)) * k_norm_weight.float().view(1, n_layers, 1, head_dim)
    half = rotary_dim // 2
    cs = cos_sin_cache[positions].float()  # [total, rotary_dim]
    cos, sin = cs[:, :half].view(total, 1, 1, half), cs[:, half:].view(total, 1, 1, half)
    x1, x2 = k[..., :half].clone(), k[..., half:rotary_dim].clone()
    k[..., :half] = x1 * cos - x2 * sin
    k[..., half:rotary_dim] = x2 * cos + x1 * sin
    k = k.to(kv.dtype).permute(1, 0, 2, 3)
    v = v.permute(1, 0, 2, 3)
    if k_out is None:
        return k.contiguous(), v.contiguous()
    k_out.copy_(k)
    v_out.copy_(v)
    return k_out, v_out


def _helper(n_layers=3, heads=2, head_dim=16, hidden=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = FKM.FusedKVMaterializeHelper.__new__(FKM.FusedKVMaterializeHelper)
    h.num_kv_heads, h.head_dim, h.n_layers = heads, head_dim, n_layers
    h.kv_size = heads * head_dim
    h.layer_out_dim = 2 * h.kv_size
    h.rotary_dim = head_dim
    h.device = torch.device("cpu")
    h.max_position_hint = None
    h._mm_out_supported = True
    h._workspace_capacity = 0
    h._workspace_dtype = None
    h._proj_workspace = h._k_workspace = h._v_workspace = None
    h.flat_kv_weight_t = torch.randn(hidden, n_layers * h.layer_out_dim, generator=g)
    h.k_norm_weights = torch.rand(n_layers, head_dim, generator=g) + 0.5
    h.eps_values = torch.full((n_layers,), 1e-6)
    cache = torch.randn(4096, head_dim, generator=g)
    h._ensure_rope_cache = lambda max_position: cache
    return h, g


def _run(h, ctx, pos, rows_writer):
    out_k = [torch.zeros(ctx.shape[0], h.num_kv_heads, h.head_dim) for _ in range(h.n_layers)]
    out_v = [torch.zeros_like(t) for t in out_k]
    seen = []

    def whole(layer, k, v):
        out_k[layer].copy_(k)
        out_v[layer].copy_(v)

    def rows(layer, k, v, r0, r1):
        out_k[layer][r0:r1].copy_(k)
        out_v[layer][r0:r1].copy_(v)
        if layer == 0:
            seen.append((r0, r1))

    h.materialize(ctx, pos, whole, write_layer_kv_rows=rows if rows_writer else None)
    return torch.stack(out_k), torch.stack(out_v), seen


def _patch(monkeypatch, tile_rows):
    monkeypatch.setattr(FKM, "_fused_norm_rope_stacked", _ref_norm_rope)
    monkeypatch.setattr(FKM.FusedKVMaterializeHelper, "tile_rows", lambda self, dtype: tile_rows)


def test_tiles_write_the_same_kv_bit_for_bit(monkeypatch):
    _patch(monkeypatch, 64)
    h, g = _helper()
    ctx = torch.randn(1000, 32, generator=g)
    pos = torch.randint(0, 4000, (1000,), generator=g)
    k_t, v_t, seen = _run(h, ctx, pos, rows_writer=True)
    assert seen == [(r, min(1000, r + 64)) for r in range(0, 1000, 64)]
    h2, _ = _helper()
    monkeypatch.setattr(FKM.FusedKVMaterializeHelper, "tile_rows", lambda self, dtype: 1 << 20)  # one pass, untiled
    k_1, v_1, seen1 = _run(h2, ctx, pos, rows_writer=True)
    assert seen1 == []
    assert torch.equal(k_t, k_1) and torch.equal(v_t, v_1)


def test_workspace_never_grows_past_one_tile(monkeypatch):
    _patch(monkeypatch, 128)
    h, g = _helper()
    for n in (10, 100, 129, 5000, 300):
        _run(h, torch.randn(n, 32, generator=g), torch.randint(0, 4000, (n,), generator=g), rows_writer=True)
        assert h._workspace_capacity <= 128
        assert h._proj_workspace.shape[0] <= 128 and h._k_workspace.shape[1] <= 128


def test_prefix_valid_path_runs_long_context_on_transient_buffers(monkeypatch):
    _patch(monkeypatch, 64)
    h, g = _helper()
    ctx = torch.randn(500, 32, generator=g)
    pos = torch.randint(0, 4000, (500,), generator=g)
    k_w, v_w, _ = _run(h, ctx, pos, rows_writer=False)
    assert h._workspace_capacity == 0  # nothing kept
    h2, _ = _helper()
    k_t, v_t, _ = _run(h2, ctx, pos, rows_writer=True)
    assert torch.equal(k_w, k_t) and torch.equal(v_w, v_t)


def test_short_context_uses_the_persistent_workspace(monkeypatch):
    _patch(monkeypatch, 64)
    h, g = _helper()
    _run(h, torch.randn(40, 32, generator=g), torch.randint(0, 4000, (40,), generator=g), rows_writer=True)
    assert h._workspace_capacity == 40
    _run(h, torch.randn(50, 32, generator=g), torch.randint(0, 4000, (50,), generator=g), rows_writer=True)
    assert h._workspace_capacity == 64  # doubling capped at the tile


def test_tile_rows_follow_the_budget():
    # 4 x layers x kv_size elements per row: 5 layers x 512 x 2 B x 4 = 20 KiB -> 64 MiB holds 3276 -> 3264 rows
    assert FKM.kv_mat_tile_rows(5, 512, 2, tile_mib=64) == 3264
    assert FKM.kv_mat_tile_rows(5, 512, 2, tile_mib=64) * 4 * 5 * 512 * 2 <= 64 * MIB
    assert FKM.kv_mat_tile_rows(200, 4096, 4, tile_mib=1) == FKM.KV_MAT_TILE_ROW_STEP  # never below one step
