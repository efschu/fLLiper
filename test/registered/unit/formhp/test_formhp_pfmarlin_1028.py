# SPDX-License-Identifier: Apache-2.0
"""formhp-pfmarlin-1028: the Form B tier's Marlin MoE call without the torch custom-op round trip (P5 resident).

``fused_marlin_moe`` is a registered custom op (``torch.ops.flliper.fused_marlin_moe``) so torch.compile treats it as opaque.
Form B calls it eagerly (or inside a CUDA graph capture) ~200 times a prefill round per card; every call boxed ~16 keyword
arguments through the dispatcher into the Python fallback and back -- measured 52 us per call on meta tensors (14.5 of them the
fake impl's empty_like), i.e. ~40 us of pure dispatch, all with the GIL held. ``marlin_masked_moe`` now calls the same Python
function directly (``fused_marlin_moe_impl``), the op stays for torch.compile (``torch.compiler.is_compiling()`` -> the op).
``FLLIPER_FORMHP_MARLIN_DIRECT`` (default on; 0 = the op).
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_marlin_grouped as M
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as F


def _block(S=8, H=256, I=128):
    return M.MarlinExpertBlock(w13=torch.zeros((S, H // 16, 4 * I), dtype=torch.int32),
                               w2=torch.zeros((S, I // 16, 2 * H), dtype=torch.int32),
                               s13=torch.zeros((S, H // 16, 2 * I), dtype=torch.float8_e4m3fn),
                               s2=torch.zeros((S, I // 16, H), dtype=torch.float8_e4m3fn),
                               gs13=torch.ones((S, 1)), gs2=torch.ones((S, 1)), gs13_f32=None, gs2_f32=None)


def _inputs(T=5, k=4, S=8, H=256):
    g = torch.Generator().manual_seed(1)
    return (torch.randn((T, H), generator=g).to(torch.bfloat16),
            torch.randint(-1, S, (T, k), generator=g, dtype=torch.int32), torch.rand((T, k), generator=g))


@pytest.mark.parametrize("mode", ["filtered", "compact", "zero_row"])
def test_masked_moe_calls_the_python_impl_not_the_op(mode, monkeypatch):
    seen = []

    def fake_impl(**kw):
        seen.append(("impl", kw["topk_ids"].shape, kw.get("compact_lanes", False)))
        return torch.zeros_like(kw["hidden_states"])

    def fake_op(**kw):
        seen.append(("op",))
        return torch.zeros_like(kw["hidden_states"])

    monkeypatch.setattr(F, "fused_marlin_moe_impl", fake_impl, raising=False)
    monkeypatch.setattr(F, "fused_marlin_moe", fake_op)
    monkeypatch.setattr(M, "FUSED_MARLIN_MOE", None)
    monkeypatch.setattr(M, "FUSED_MARLIN_IMPL", None, raising=False)
    monkeypatch.setattr(M, "resolve_mode", lambda mode=None, tokens=None, slots=None: mode)
    real = M._direct_on
    monkeypatch.setattr(M, "_direct_on", lambda hs=None: real(None))  # a card's tensors (the device test is its own case)
    h, ids, w = _inputs()
    M.marlin_masked_moe(h, _block(), ids, w, mode=mode)
    assert seen and seen[0][0] == "impl"


def test_switch_off_and_compiling_take_the_op(monkeypatch):
    seen = []
    monkeypatch.setattr(F, "fused_marlin_moe_impl", lambda **kw: (seen.append("impl"), torch.zeros_like(kw["hidden_states"]))[1],
                        raising=False)
    monkeypatch.setattr(F, "fused_marlin_moe", lambda **kw: (seen.append("op"), torch.zeros_like(kw["hidden_states"]))[1])
    monkeypatch.setattr(M, "FUSED_MARLIN_MOE", None)
    monkeypatch.setattr(M, "FUSED_MARLIN_IMPL", None, raising=False)
    real = M._direct_on
    monkeypatch.setattr(M, "_direct_on", lambda hs=None: real(None))
    h, ids, w = _inputs()
    monkeypatch.setenv("FLLIPER_FORMHP_MARLIN_DIRECT", "0")
    M.marlin_masked_moe(h, _block(), ids, w, mode="filtered")
    monkeypatch.setenv("FLLIPER_FORMHP_MARLIN_DIRECT", "1")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M.marlin_masked_moe(h, _block(), ids, w, mode="filtered")
    assert seen == ["op", "op"]


def test_the_impl_is_the_function_the_op_runs():
    assert F.fused_marlin_moe_impl.__name__ == "fused_marlin_moe" and F.fused_marlin_moe_impl is not F.fused_marlin_moe
    assert hasattr(torch.ops.flliper, "fused_marlin_moe")  # the op's name is unchanged for torch.compile users


def test_a_non_cuda_call_keeps_the_op_contract(monkeypatch):
    seen = []
    monkeypatch.setattr(F, "fused_marlin_moe", lambda **kw: (seen.append("op"), torch.zeros_like(kw["hidden_states"]))[1])
    monkeypatch.setattr(M, "FUSED_MARLIN_MOE", None)
    h, ids, w = _inputs()
    M.marlin_masked_moe(h, _block(), ids, w, mode="filtered")  # CPU tensors: the op (meta / CPU contract tests)
    assert seen == ["op"]


def test_the_arena_contract_is_checked_once_per_arena(monkeypatch):
    calls = []
    real = M._check_arena
    monkeypatch.setattr(M, "_check_arena", lambda arena, h: (calls.append(id(arena)), real(arena, h))[1])
    M._ARENA_OK.clear()
    blk, other = _block(), _block()
    h, ids, w = _inputs()
    for _ in range(3):
        M.check_marlin_call(h, blk, ids, w, "filtered")
    M.check_marlin_call(h, other, ids, w, "filtered")
    assert calls == [id(blk), id(other)]


def test_a_bad_arena_still_raises_every_time():
    blk = _block()
    bad = M.MarlinExpertBlock(w13=blk.w13, w2=blk.w2, s13=blk.s13.to(torch.float16), s2=blk.s2, gs13=blk.gs13, gs2=blk.gs2,
                              gs13_f32=None, gs2_f32=None)
    h, ids, w = _inputs()
    for _ in range(2):
        with pytest.raises(M.MarlinCallError):
            M.check_marlin_call(h, bad, ids, w, "filtered")
    with pytest.raises(M.MarlinCallError):  # the per-call checks stay per call
        M.check_marlin_call(h, blk, ids.to(torch.int64), w, "filtered")


def test_a_reassigned_arena_tensor_is_checked_again():
    M._ARENA_OK.clear()
    blk = _block()
    h, ids, w = _inputs()
    M.check_marlin_call(h, blk, ids, w, "filtered")
    blk.s13 = blk.s13.to(torch.float16)  # a grown / swapped block field: the contract is re-checked, and fails
    with pytest.raises(M.MarlinCallError):
        M.check_marlin_call(h, blk, ids, w, "filtered")


def test_the_arena_cache_never_keeps_an_arena_alive():
    """formb162 (e1f63c8ee) died: TP1 (3080) OOM in the peer's cold apply. The peer converts every cold wave into a
    FRESH MarlinExpertBlock (ggml_gate_up_to_marlin_gpu) and hands it to marlin_masked_moe; the arena cache held each one
    (and its tensors) by strong reference -- every converted wave stayed on the card."""
    import gc
    import weakref

    M._ARENA_OK.clear()
    h, ids, w = _inputs()
    refs = []
    for _ in range(50):
        blk = _block()
        M.check_marlin_call(h, blk, ids, w, "filtered")
        refs.append((weakref.ref(blk), weakref.ref(blk.w13)))
        del blk
    gc.collect()
    assert all(r() is None and t() is None for r, t in refs)   # nothing kept alive
    assert len(M._ARENA_OK) <= 1                              # dead entries leave the cache


def test_dead_arenas_leave_the_cache():
    import gc

    M._ARENA_OK.clear()
    h, ids, w = _inputs()
    blocks = [_block() for _ in range(20)]  # alive together: distinct ids
    for b in blocks:
        M.check_marlin_call(h, b, ids, w, "filtered")
    assert len(M._ARENA_OK) == 20
    del blocks, b
    gc.collect()
    assert len(M._ARENA_OK) == 0
