# SPDX-License-Identifier: Apache-2.0
"""formhp-int4oom-1031: the load's transient pool stranded one segment per new largest tier layer during the WNA16 Marlin repack.

formb228 int4 (9639e7855), boot_weg2_dkrnfint4bbar1sw310312337_9639e7855d_1031_233722.D.log TP2 (3080):
  FORMHP-CONSTRUCT rank 2 role=peer2 tier slots=148 of 512 experts (per layer 79..187, 7124 expert-layers)
  compressed_tensors_wNa16_moe.py _repack_to_marlin -> gptq_marlin_moe_repack torch.empty: "Tried to allocate 294.00 MiB ... 95.44 MiB
  is free" -- 187 slots x 1.5625 MiB (int32 [H/16, 2*2I] at H 2560, I 640) = 292.2 MiB -> the 294 MiB segment.
formb227 int4 (e6319a3cc), boot_..._1031_214125.D.log TP2: per layer 97..178 (largest output 278 MiB), and after the load
  "PDFLIP-TAG-POOL load transient pool RELEASED reason=after-load freed_gib=1.13" -- the pool held ~4x its largest transient.

The pool is ONE live private MemPool for the whole load (pdflip_memory_saver._transient_pool): torch returns none of its free segments
and merges no blocks across segments, so each layer whose w13 repack output is larger than every earlier one cuts a new exact-size
segment and the smaller ones stay stranded (the pfcreep class, formhp-pfcreep-1031). Which layer is largest -- and how far the stair
climbs -- follows the heat prior's per-layer slot spread (79..187 vs 97..178), not the code. Fix: cut the pool once to the largest tier
layer's repack transient before the first repack (``warm_load_pool``); every layer then splits that block.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import random
import types
from bisect import bisect_left, insort

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16_moe as W  # noqa: E402
from flliper.srt.managers import pdflip_memory_saver as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
H, I = 2560, 640
W13_PER_EXPERT = H * 2 * I // 2  # the int32 [H/16, 2*2I] Marlin w13 of one expert = H x 2I / 2 bytes = 1.5625 MiB
W2_PER_EXPERT = I * H // 2       # 0.78125 MiB


class PoolModel:
    """torch CUDACachingAllocator large blocks of ONE live private pool, one stream: best fit, split when the rest > 1 MiB, merge only
    inside a segment, >= 10 MiB -> own segment rounded to 2 MiB, nothing released."""

    def __init__(self):
        self.free, self.blocks, self.seg_bytes, self._next = [], {}, 0, 0

    def malloc(self, nbytes):
        n = -(-int(nbytes) // 512) * 512
        i = bisect_left(self.free, (n, -1))
        if i < len(self.free):
            size, addr = self.free.pop(i)
        else:
            size = max(20 * MIB, -(-n // (2 * MIB)) * 2 * MIB) if n >= 10 * MIB else 20 * MIB
            addr, self._next = self._next, self._next + size + (1 << 40)
            self.seg_bytes += size
            self.blocks[addr] = [size, addr, True]
        if size - n > MIB:
            self.blocks[addr + n] = [size - n, self.blocks[addr][1], True]
            insort(self.free, (size - n, addr + n))
            self.blocks[addr][0] = n
        self.blocks[addr][2] = False
        return addr

    def release(self, addr):
        size, seg, _ = self.blocks[addr]
        nxt = addr + size
        if nxt in self.blocks and self.blocks[nxt][1] == seg and self.blocks[nxt][2]:
            self.free.remove((self.blocks[nxt][0], nxt))
            size += self.blocks.pop(nxt)[0]
        prev = [a for a, b in self.blocks.items() if b[1] == seg and a + b[0] == addr and b[2]]
        if prev:
            p = prev[0]
            self.free.remove((self.blocks[p][0], p))
            size += self.blocks[p][0]
            del self.blocks[addr]
            addr = p
        self.blocks[addr] = [size, seg, True]
        insort(self.free, (size, addr))


def _load(slots_by_layer, warm=0):
    """The repack of every tier layer in load order: w13 output (copied into the arena, freed), then w2 output (same)."""
    pool = PoolModel()
    if warm:
        pool.release(pool.malloc(warm))
    for s in slots_by_layer:
        pool.release(pool.malloc(s * W13_PER_EXPERT))
        pool.release(pool.malloc(s * W2_PER_EXPERT))
    return pool.seg_bytes / MIB


def _spread(lo, hi, n=48, seed=0):
    rnd = random.Random(seed)
    v = [lo, hi] + [rnd.randint(lo, hi) for _ in range(n - 2)]
    rnd.shuffle(v)
    return v


def test_the_294_mib_allocation_is_the_largest_layer():
    assert -(-(187 * W13_PER_EXPERT) // (2 * MIB)) * 2 == 294  # MiB: the boot's "Tried to allocate 294.00 MiB"


@pytest.mark.parametrize("lo,hi", [(97, 178), (79, 187)])
def test_the_stair_and_the_warm_pool(lo, hi):
    """Without the warm cut the pool is the sum of the record layers' outputs (several times the largest); with it, the largest."""
    worst = max(_load(_spread(lo, hi, seed=s)) for s in range(20))
    largest = -(-(hi * W13_PER_EXPERT) // (2 * MIB)) * 2
    assert worst > 2.5 * largest                                     # formb227: freed_gib 1.13 for a largest 280 MiB segment
    for s in range(20):
        lay = _spread(lo, hi, seed=s)
        assert _load(lay, warm=hi * W13_PER_EXPERT) == largest       # one segment, every layer splits it


def test_need_bytes_and_tier_max(monkeypatch):
    layer = types.SimpleNamespace(w13_weight_packed=torch.zeros(150, H // 8, 2 * I, dtype=torch.int32))
    assert W.repack_pool_need_bytes(layer) == 150 * W13_PER_EXPERT
    assert W.repack_pool_need_bytes(layer, 187) == 187 * W13_PER_EXPERT
    from flliper.srt import formhp_construct as fc

    boot = types.SimpleNamespace(tables=types.SimpleNamespace(layer_counts=lambda tier: np.array([79, 120, 187, 150])))
    monkeypatch.setattr(fc, "get_process_boot", lambda: (boot, "peer2"))
    assert W._max_tier_slots() == 187
    monkeypatch.setattr(fc, "get_process_boot", lambda: None)
    assert W._max_tier_slots() is None


def test_warm_load_pool_once_and_notaus(monkeypatch):
    monkeypatch.setitem(S._LOAD_POOL_WARM, "bytes", 0)
    monkeypatch.delenv("FLLIPER_FORMHP_LOAD_POOL_WARM", raising=False)
    assert S.warm_load_pool(4 * MIB, "cpu", "test") == 4 * MIB
    seen = []
    real = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: seen.append(a) or real(*a, **k))
    assert S.warm_load_pool(3 * MIB, "cpu", "test") == 4 * MIB and seen == []   # smaller: nothing cut again
    assert S.warm_load_pool(6 * MIB, "cpu", "test") == 6 * MIB and len(seen) == 1
    monkeypatch.setitem(S._LOAD_POOL_WARM, "bytes", 0)
    monkeypatch.setenv("FLLIPER_FORMHP_LOAD_POOL_WARM", "0")
    assert S.warm_load_pool(6 * MIB, "cpu", "test") == 0


def test_repack_calls_the_warm_before_the_first_repack():
    import inspect

    src = inspect.getsource(W.CompressedTensorsWNA16MoE._repack_to_marlin)
    i_warm, i_rep = src.find("_warm_repack_pool(layer)"), src.find("marlin_w13_qweight = gptq_marlin_moe_repack(")
    assert 0 <= i_warm < i_rep
