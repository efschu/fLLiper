# SPDX-License-Identifier: Apache-2.0
"""formhp-fusedkv-lazy-rope-1101: the DFLASH fused-KV RoPE guard must count WRITTEN rows.

Finding (boot formb230n, log): "DFLASH fused KV initialization failed, falling back to sequential
path: RoPE cos/sin cache is too short for fused KV materialization: max_position=1048583, cache_len=1048960".
The helper cached its rope length from the TENSOR length (= the whole lazy reservation) and its growth guard
`max_position + 1 > self._reserved_rope_cache_len` then never fired, while the raise-checked fill
(`written_rows`) stayed at the small initial chunk -- every position between fill and reservation died in the
fallback although the rows were still free to fill. Fix: seed `_reserved_rope_cache_len` with
`written_rows()` (lazy_cos_sin_cache.py:272), the same rule the growth branch already follows.

Checked here (CPU, real FusedKVMaterializeHelper.__init__/_ensure_rope_cache and real written_rows; the
rotary layer is a stand-in holding the documented lazy state + fill contract from base.py):
* lazy cache, needed position inside the reservation but past the fill -> ensure/fill runs, no raise;
* growth is incremental and idempotent (no re-fill while the fill already covers the position);
* eager cache (no lazy state) keeps the old numbers exactly: reserved == shape[0], no raise inside, raise past;
* position beyond the lazy capacity still raises with the named numbers.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.kernels.ops.speculative.fused_kv_materialize import (
    FusedKVMaterializeHelper,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

COLS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 4


class _LazyRotary:
    """Stand-in for RotaryEmbedding with an installed lazy cache (T1).

    Holds the same state base.py/lazy_cos_sin_cache.py document: cos_sin_cache IS the whole reservation,
    `_lazy_cos_sin.filled` counts written rows, `_ensure_cos_sin_cache_length(needed)` fills in place up to
    min(capacity, max(needed + 1, filled + chunk)) and never shrinks the fill.
    """

    def __init__(self, capacity: int, filled: int, chunk: int):
        self.rotary_dim = COLS
        self.is_neox_style = True
        self.cos_sin_cache = torch.zeros(capacity, COLS, dtype=torch.float32)
        self.cos_sin_cache[:filled] = 0.5
        self._lazy_cos_sin = type("S", (), {})()
        self._lazy_cos_sin.capacity = capacity
        self._lazy_cos_sin.filled = filled
        self._chunk = chunk
        self.ensure_calls = []

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int) -> None:
        self.ensure_calls.append(needed_max_pos)
        state = self._lazy_cos_sin
        if needed_max_pos < state.filled:
            return
        new_filled = min(
            state.capacity, max(needed_max_pos + 1, state.filled + self._chunk)
        )
        self.cos_sin_cache[state.filled:new_filled] = 0.5
        state.filled = new_filled


def _make_helper(rotary, max_position_hint):
    attn = type(
        "A",
        (),
        {},
    )()
    attn.num_kv_heads = NUM_KV_HEADS
    attn.head_dim = HEAD_DIM
    attn.rotary_emb = rotary
    attn.qkv_proj = type("P", (), {})()
    attn.qkv_proj.weight = torch.zeros(
        8 + 2 * NUM_KV_HEADS * HEAD_DIM, 6, dtype=torch.float32
    )
    attn.q_size = 8
    attn.kv_size = NUM_KV_HEADS * HEAD_DIM
    attn.k_norm = type("N", (), {})()
    attn.k_norm.weight = torch.ones(HEAD_DIM, dtype=torch.float32)
    attn.k_norm.variance_epsilon = 1e-6
    layer = type("L", (), {})()
    layer.self_attn = attn
    return FusedKVMaterializeHelper(
        [layer],
        rotary,
        NUM_KV_HEADS,
        HEAD_DIM,
        torch.device("cpu"),
        max_position_hint=max_position_hint,
    )


def test_lazy_fill_within_reservation_does_not_raise():
    # Mirrors the boot pair (hint 1048584 -> max_position 1048583 vs reservation 1048960) at small scale:
    # capacity 1000, initial fill 8, needed 999. The old shape[0] seed skipped the fill and the raise fired.
    rotary = _LazyRotary(capacity=1000, filled=8, chunk=64)
    helper = _make_helper(rotary, max_position_hint=1000)
    assert helper.max_position_hint == 999
    # __init__ already ran the hint through _ensure_rope_cache: ensure fired and the fill grew.
    assert rotary.ensure_calls == [999]
    assert rotary._lazy_cos_sin.filled == 1000
    assert helper._reserved_rope_cache_len == 1000
    cache = helper._ensure_rope_cache(999)
    assert cache.shape[0] == 1000
    # Rows the fused kernel will read carry values (both halves of the ensure step).
    assert float(rotary.cos_sin_cache[999, 0]) == 0.5


def test_lazy_growth_is_incremental_and_idempotent():
    rotary = _LazyRotary(capacity=1000, filled=8, chunk=64)
    helper = _make_helper(rotary, max_position_hint=None)
    assert helper._reserved_rope_cache_len == 8
    helper._ensure_rope_cache(50)
    assert rotary._lazy_cos_sin.filled == max(51, 8 + 64)
    filled_after_50 = rotary._lazy_cos_sin.filled
    helper._ensure_rope_cache(40)  # already covered -> no refill
    assert rotary._lazy_cos_sin.filled == filled_after_50
    # The cached written count already covers 40, so the helper does not even
    # call the fill hook again: the only ensure call so far is the one for 50.
    assert rotary.ensure_calls == [50]
    helper._ensure_rope_cache(120)
    assert rotary._lazy_cos_sin.filled >= 121


def test_eager_cache_unchanged():
    rotary = type("E", (), {})()
    rotary.rotary_dim = COLS
    rotary.is_neox_style = True
    rotary.cos_sin_cache = torch.zeros(64, COLS, dtype=torch.float32)
    helper = _make_helper(rotary, max_position_hint=64)
    # No lazy state: written_rows IS shape[0], so the seed keeps the old value bit for bit.
    assert helper._reserved_rope_cache_len == 64
    cache = helper._ensure_rope_cache(63)
    assert cache.shape[0] == 64
    try:
        helper._ensure_rope_cache(64)
    except RuntimeError as exc:
        assert "max_position=64" in str(exc) and "cache_len=64" in str(exc)
    else:
        raise AssertionError("position past an eager cache must raise")


def test_lazy_position_beyond_capacity_still_raises():
    rotary = _LazyRotary(capacity=1000, filled=8, chunk=64)
    helper = _make_helper(rotary, max_position_hint=None)
    try:
        helper._ensure_rope_cache(1200)
    except RuntimeError as exc:
        assert "max_position=1200" in str(exc) and "cache_len=1000" in str(exc)
    else:
        raise AssertionError("position beyond the lazy capacity must raise")
