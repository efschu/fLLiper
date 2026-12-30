# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-xkv-1028: FORMHP-XKV-LAYERS -- the DFLASH draft-KV commit of all draft layers in one cast + one launch.

py-spy formb165 bs1: x_kv's per-layer loop (fused_kv_materialize.materialize -> memory_pool.set_kv_buffer_prefix_valid, a bf16 -> fp8
cast + a Triton launch per layer) ~0.55 ms a round of scheduler CPU. The new kernel runs here under TRITON_INTERPRET=1 (compiled and
executed without a GPU): the self-test, its teeth, and the pool method against the per-layer method byte for byte. Gates and the
materialize branch in process. Red on b50600b5b."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python")

_MK = """
import torch
from flliper.srt.mem_cache import memory_pool as mp

class FakePool(mp.MHATokenToKVPool):
    def __init__(self, n_layers, slots, row_dim, dtype, store_dtype, seed):
        g = torch.Generator().manual_seed(seed)
        nbytes = row_dim * torch.empty((), dtype=store_dtype).element_size()
        self.k_buffer = [torch.randint(0, 256, (slots, nbytes), generator=g, dtype=torch.uint8).view(store_dtype).view(slots, row_dim)
                         for _ in range(n_layers)]
        self.v_buffer = [torch.randint(0, 256, (slots, nbytes), generator=g, dtype=torch.uint8).view(store_dtype).view(slots, row_dim)
                         for _ in range(n_layers)]
        self.dtype, self.store_dtype, self.row_dim, self.size, self.page_size = dtype, store_dtype, row_dim, slots - 1, 1

    def local_slot(self, layer_id):
        return layer_id

class Attn:
    def __init__(self, i):
        self.layer_id, self.k_scale, self.v_scale = i, None, None
"""


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_selftest_passes_under_the_interpreter_and_has_teeth():
    res = _run("""
        r = []
        for src, dt, st, rd in ((torch.bfloat16, torch.float8_e4m3fn, torch.uint8, 128), (torch.bfloat16, torch.bfloat16, torch.bfloat16, 64)):
            ok, why = mp.prefix_valid_layers_selftest("cpu", src_dtype=src, dtype=dt, store_dtype=st, row_dim=rd, n_layers=5)
            r.append(ok)
        real = mp.layer_buffer_offsets
        mp.layer_buffer_offsets = lambda k, v, d: tuple(torch.zeros_like(t) for t in real(k, v, d))  # every layer into layer 0
        ok, why = mp.prefix_valid_layers_selftest("cpu", src_dtype=torch.bfloat16, dtype=torch.float8_e4m3fn, store_dtype=torch.uint8,
                                                  row_dim=128, n_layers=5)
        r.append(ok)
        print("RES", r)
    """)
    assert res == "[True, True, False]", res


def test_pool_method_equals_the_per_layer_method_byte_for_byte():
    res = _run("""
        mp._is_cuda = True  # the Triton paths (the interpreter runs them on the CPU)
        L, bs, block, slots, rd = 5, 3, 8, 96, 128
        g = torch.Generator().manual_seed(7)
        k = (torch.randn(L, bs * block, 2, rd // 2, generator=g) * 3).to(torch.bfloat16)
        v = (torch.randn(L, bs * block, 2, rd // 2, generator=g) * 3).to(torch.bfloat16)
        loc = (torch.randperm(slots - 2, generator=g)[: bs * block] + 1).view(bs, block).to(torch.int64)
        commit = torch.tensor([3, 8, 1], dtype=torch.int32)
        a = FakePool(L, slots, rd, torch.float8_e4m3fn, torch.uint8, 1)
        b = FakePool(L, slots, rd, torch.float8_e4m3fn, torch.uint8, 1)
        attns = [Attn(i) for i in range(L)]
        for i in range(L):
            a.set_kv_buffer_prefix_valid(attns[i], loc, commit, k[i].clone(), v[i].clone(), None, None)
        handled = b.set_kv_buffer_prefix_valid_layers(attns, loc, commit, k.clone(), v.clone())
        same = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a.k_buffer + a.v_buffer, b.k_buffer + b.v_buffer))
        print("RES", [handled, b._xkv_layers_ok, same])
    """)
    assert res == "[True, True, True]", res


def test_pool_method_gates(monkeypatch):
    from flliper.srt.mem_cache import memory_pool as mp

    monkeypatch.setattr(mp, "_is_cuda", True)
    pool = object.__new__(mp.MHATokenToKVPool)
    pool.dtype, pool.store_dtype, pool.row_dim = torch.float8_e4m3fn, torch.uint8, 8
    pool.k_buffer = [torch.zeros(4, 8, dtype=torch.uint8) for _ in range(2)]
    pool.v_buffer = [torch.zeros(4, 8, dtype=torch.uint8), torch.zeros(5, 8, dtype=torch.uint8)]  # not uniform
    pool.local_slot = lambda i: i
    attns = [types.SimpleNamespace(layer_id=i, k_scale=None, v_scale=None) for i in range(2)]
    loc, commit = torch.zeros(1, 2, dtype=torch.int64), torch.ones(1, dtype=torch.int32)
    k = torch.zeros(2, 2, 8, dtype=torch.bfloat16)
    monkeypatch.setenv(mp.XKV_LAYERS_ENV, "0")
    assert pool.set_kv_buffer_prefix_valid_layers(attns, loc, commit, k, k) is False
    monkeypatch.delenv(mp.XKV_LAYERS_ENV)
    attns[1].k_scale = 0.5  # a scale with a cast: the per-layer division stays
    assert pool.set_kv_buffer_prefix_valid_layers(attns, loc, commit, k, k) is False
    attns[1].k_scale = None
    assert pool.set_kv_buffer_prefix_valid_layers(attns, loc, commit, k, k) is False and pool._xkv_layers_ok is False
    monkeypatch.setattr(mp, "_is_cuda", False)
    monkeypatch.setattr(mp, "_is_hip", False)
    pool2 = object.__new__(mp.MHATokenToKVPool)
    assert pool2.set_kv_buffer_prefix_valid_layers(attns, loc, commit, k, k) is False


def test_materialize_takes_the_all_layers_writer_and_falls_back():
    from flliper.kernels.ops.speculative import fused_kv_materialize as fk

    h = object.__new__(fk.FusedKVMaterializeHelper) if hasattr(fk, "FusedKVMaterializeHelper") else None
    if h is None:
        cls = next(c for c in vars(fk).values() if isinstance(c, type) and hasattr(c, "materialize") and hasattr(c, "_project_rows"))
        h = object.__new__(cls)
    h.device = torch.device("cpu")
    h.flat_kv_weight_t = torch.zeros(1, dtype=torch.bfloat16)
    h.max_position_hint = 100
    h.n_layers = 3
    h._ensure_rope_cache = lambda m: None
    h.tile_rows = lambda dt: 1 << 20
    h._ensure_workspace = lambda n, dt: None
    ks = torch.arange(3 * 2).view(3, 2).float()
    h._project_rows = lambda x, p, c, persistent: (ks, ks + 100)
    per_layer = []
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    pos = torch.zeros(2, dtype=torch.int64)
    h.materialize(x, pos, write_layer_kv=lambda i, k, v: per_layer.append(i), write_all_layers_kv=lambda k, v: True)
    assert per_layer == []
    h.materialize(x, pos, write_layer_kv=lambda i, k, v: per_layer.append(i), write_all_layers_kv=lambda k, v: False)
    assert per_layer == [0, 1, 2]


_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.mem_cache import memory_pool as mp
    from flliper.test import triton_compile_check as tcc
    with tcc.capture(mp, "set_kv_buffer_prefix_valid_layers_tiled") as rec:
        for rd, st in ((128, torch.uint8), (256, torch.uint8), (64, torch.bfloat16), (2048, torch.uint8)):
            L, bs, block, slots = 5, 2, 8, 64
            kb = [torch.zeros(slots, rd, dtype=st) for _ in range(L)]
            vb = [torch.zeros(slots, rd, dtype=st) for _ in range(L)]
            k = torch.zeros(L, bs * block, rd, dtype=st)
            loc = torch.arange(bs * block, dtype=torch.int64).view(bs, block)
            commit = torch.full((bs,), block, dtype=torch.int32)
            mp._set_kv_buffer_prefix_valid_layers_impl(k, k, kb, vb, loc, commit, row_dim=rd, store_dtype=st, size_limit=slots)
    out = []
    for cc in (120, 86):
        res = tcc.compile_all(rec, cc=cc)
        out.append([len(rec), len(res), [kk + " -> " + e for kk, e in res if e is not None][:3]])
    print("RES", out)
    """
)


def test_the_layers_kernel_compiles_for_sm120_and_sm86_without_a_gpu():
    import ast

    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    for n_launch, n_variants, bad in ast.literal_eval(out[0][4:]):
        assert n_launch == 4 and n_variants >= 3, (n_launch, n_variants)
        assert bad == [], bad
