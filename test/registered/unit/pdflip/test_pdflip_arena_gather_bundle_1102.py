"""GIL inventory (1102): the run-mode arena write gathers its layers into the stage with the hicache pointer kernel in ONE launch instead of
4 x L torch launches (arena_pool._gather_bundled). Pinned here on a CPU box by replaying the kernel's pointer math (arena_gather.emulate_all_mla):
the stage bytes equal the torch gather bit for bit (several layers, page sizes, shuffled token rows), the switch and the named fallbacks."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt.environ import envs
from flliper.srt.mem_cache.pool_host import arena_pool as ap
from flliper.srt.pdflip import arena_gather as ag


def _pool(L, N, cell, seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda: [torch.randint(0, 255, (N, cell), dtype=torch.uint8, generator=g) for _ in range(L)]  # noqa: E731
    return types.SimpleNamespace(k_buffer=mk(), v_buffer=mk())


def _case(L=5, P=4, cell=64, pages=6, N=64, seed=1):
    pool = _pool(L, N, cell, seed)
    block, run = P * cell, L * P * cell
    g = torch.Generator().manual_seed(seed + 7)
    dc = torch.randperm(N, generator=g)[:pages * P].to(torch.int64)
    return pool, dc, pages, P, L, cell, block, run


def _emulated_kernel(calls):
    def fake(*, ptr_dst, indices_dst, ptr_src, indices_src, cache_src_stride_bytes, cache_dst_stride_bytes, element_size, block_quota):
        calls.append(dict(element=element_size, n=int(indices_src.numel()), layers=int(ptr_src.numel()), quota=block_quota))
        ag.emulate_all_mla(ptr_dst.tolist(), indices_dst, ptr_src.tolist(), indices_src, cache_src_stride_bytes,
                           cache_dst_stride_bytes, element_size)
    return fake


@pytest.fixture
def cpu_card(monkeypatch):
    calls = []
    monkeypatch.setattr(ap, "_gather_on_card", lambda dev: True)
    monkeypatch.setattr(ap, "_pinned_to", lambda t, dev: t)
    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", _emulated_kernel(calls))
    monkeypatch.setattr(ap, "_GATHER_BUNDLE", {"ok": None, "idx": {}, "verified": set()})
    return calls


@pytest.mark.parametrize("L,P,cell,pages", [(5, 4, 64, 6), (12, 64, 512, 3), (3, 1, 32, 9), (2, 16, 16, 1)])
def test_the_one_launch_gather_fills_the_stage_exactly_like_the_torch_gather(cpu_card, L, P, cell, pages):
    pool, dc, pages, P, L, cell, block, run = _case(L=L, P=P, cell=cell, pages=pages, N=max(64, pages * P * 2))
    stage = torch.full((pages + 2, 2 * run), 0xAB, dtype=torch.uint8)       # rows beyond ``pages`` must stay untouched
    ref = stage.clone()
    ap._gather_layers(pool, ref, dc, pages, L, block, run)
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is True
    assert torch.equal(stage, ref)
    assert len(cpu_card) == 1 and cpu_card[0]["layers"] == 2 * L and cpu_card[0]["element"] == cell and cpu_card[0]["n"] == pages * P
    assert ap._GATHER_BUNDLE["ok"] is True                                  # the first chunk was compared with the torch gather


def test_unequal_bytes_in_the_first_chunk_switch_it_off_and_the_caller_torch_gather_runs(cpu_card, monkeypatch):
    pool, dc, pages, P, L, cell, block, run = _case()
    stage = torch.zeros((pages, 2 * run), dtype=torch.uint8)

    def broken(**kw):                                                       # a kernel that writes the wrong bytes
        kw["indices_dst"] = kw["indices_dst"].flip(0)
        _emulated_kernel([])(**kw)

    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", broken)
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    assert ap._GATHER_BUNDLE["ok"] is False
    ref = torch.zeros_like(stage)
    ap._gather_layers(pool, ref, dc, pages, L, block, run)
    ap._gather_layers(pool, stage, dc, pages, L, block, run)               # what the caller does after the False
    assert torch.equal(stage, ref)
    cpu_card.clear()
    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", _emulated_kernel(cpu_card))
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False   # off stays off
    assert not cpu_card


def test_a_kernel_error_is_named_and_falls_back_never_raises(cpu_card, monkeypatch):
    pool, dc, pages, P, L, cell, block, run = _case()
    stage = torch.zeros((pages, 2 * run), dtype=torch.uint8)

    def boom(**kw):
        raise RuntimeError("nvcc: compile failed")

    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", boom)
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    assert ap._GATHER_BUNDLE["ok"] is False


def test_the_notaus_a_cpu_device_and_unsuitable_buffers_keep_the_torch_gather(cpu_card, monkeypatch):
    pool, dc, pages, P, L, cell, block, run = _case()
    stage = torch.zeros((pages, 2 * run), dtype=torch.uint8)
    assert envs.FLLIPER_FORMHP_ARENA_GATHER_BUNDLE.get() is True            # default on
    monkeypatch.setenv("FLLIPER_FORMHP_ARENA_GATHER_BUNDLE", "0")
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_GATHER_BUNDLE")
    monkeypatch.setattr(ap, "_gather_on_card", lambda dev: False)           # a CPU pool: never the card kernel
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    monkeypatch.setattr(ap, "_gather_on_card", lambda dev: True)
    pool.k_buffer[1] = pool.k_buffer[1].t().contiguous().t()                # a non-contiguous layer buffer
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    assert ap._GATHER_BUNDLE["ok"] is None and not cpu_card                 # refused, not "off for good"


def test_applicability_follows_the_kernel_element_rules():
    assert ag.gather_applicable(512, 64, 12) and ag.gather_applicable(1024, 64, 12)
    assert not ag.gather_applicable(2048, 64, 12) and not ag.gather_applicable(520, 64, 12) and not ag.gather_applicable(512, 64, 0)


def _kernel_wrong_from_row(row_from, calls=None):
    """A kernel whose dst index plan is right for the first rows and wrong from ``row_from`` on (the 'index error at row >= 2' of the review)."""
    def fake(**kw):
        idx = kw["indices_dst"].clone()
        if idx.numel() > row_from:
            idx[row_from:] = idx[row_from:].flip(0)
        kw["indices_dst"] = idx
        _emulated_kernel([])(**kw)
    return fake


def test_an_index_error_beyond_the_first_two_rows_is_caught_by_the_full_chunk_comparison(cpu_card, monkeypatch):
    pool, dc, pages, P, L, cell, block, run = _case(L=3, P=2, cell=32, pages=40, N=400)      # 40 pages = three verification steps of 16
    stage = torch.zeros((pages, 2 * run), dtype=torch.uint8)
    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", _kernel_wrong_from_row(8 * P))     # pages 0..7 fine, the rest wrong
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, torch.device("cpu")) is False
    assert ap._GATHER_BUNDLE["ok"] is False


def test_every_new_form_is_compared_in_full_once_and_a_verified_form_is_not_compared_again(cpu_card, monkeypatch):
    compares = []
    real = ap._gather_layers
    monkeypatch.setattr(ap, "_gather_layers", lambda *a, **k: (compares.append(a[3]), real(*a, **k))[1])
    pool, dc, pages, P, L, cell, block, run = _case(L=3, P=2, cell=32, pages=40, N=400)
    stage = torch.zeros((pages, 2 * run), dtype=torch.uint8)
    dev = torch.device("cpu")
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, dev) is True
    assert sum(compares) == pages and len(compares) == 3                                     # all 40 pages, in steps of 16
    del compares[:]
    assert ap._gather_bundled(pool, stage, dc, pages, P, L, block, run, cell, 16, dev) is True
    assert not compares                                                                      # the same form: no second comparison
    m2 = 7                                                                                   # a NEW form (the tail chunk of a request)
    assert ap._gather_bundled(pool, stage[:m2], dc[:m2 * P], m2, P, L, block, run, cell, 16, dev) is True
    assert sum(compares) == m2
    # a kernel that is right for the first form but wrong for a later one: the later form's comparison switches it off
    monkeypatch.setattr(ap, "jit_transfer_hicache_all_layer_mla", _kernel_wrong_from_row(3 * P))
    m3 = 5
    assert ap._gather_bundled(pool, stage[:m3], dc[:m3 * P], m3, P, L, block, run, cell, 16, dev) is False
    assert ap._GATHER_BUNDLE["ok"] is False


def test_the_jit_module_is_built_at_the_bind_and_a_failed_build_switches_the_gather_off(monkeypatch):
    import flliper.jit_kernel.hicache as hk

    seen = []
    monkeypatch.setattr(ap, "_GATHER_BUNDLE", {"ok": None, "idx": {}, "verified": set()})
    monkeypatch.setattr(hk, "can_use_hicache_jit_kernel", lambda **kw: (seen.append(kw), True)[1])
    assert ap._warm_gather_kernel(512) is True and seen == [dict(element_size=512, block_quota=16)]
    assert ap._GATHER_BUNDLE["ok"] is None
    assert ap._warm_gather_kernel(2048) is False and len(seen) == 1                         # not an element of this kernel form
    monkeypatch.setenv("FLLIPER_FORMHP_ARENA_GATHER_BUNDLE", "0")
    assert ap._warm_gather_kernel(512) is False and len(seen) == 1                          # Notaus: no build
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_GATHER_BUNDLE")
    monkeypatch.setattr(hk, "can_use_hicache_jit_kernel", lambda **kw: False)
    assert ap._warm_gather_kernel(512) is False and ap._GATHER_BUNDLE["ok"] is False
