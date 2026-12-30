# SPDX-License-Identifier: Apache-2.0
"""A stage of a pipeline reads a conversation back in its own layers only.

A page of the shared arena holds K and V of every attention layer of its tokens. The stages of the 27B's prefill group have 11, 2 and 3 of the 16 (cut 44 / 11 / 9) and each of them brought the whole pages out of the
host's RAM: three times the conversation over the one link all cards share.

Here with the real pools over a real arena file, for several cuts: what crosses the link is counted, what lies in the device rows is held against the arena and against the way before, and the ways back to whole pages are
taken once each. The states of the linear layers were cut to a stage's own layers before; the last test holds them to it."""
from __future__ import annotations

import logging
import os
import re
import shutil
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import flliper.jit_kernel.hicache as hc
from flliper.srt.mem_cache import pool_host as _ph  # noqa: F401
from flliper.srt.mem_cache.canonical_kv_page import CanonicalPageSpec
from flliper.srt.mem_cache.canonical_page_store import CanonicalPageWindow
from flliper.srt.mem_cache.pool_host import arena_pool as ap
from flliper.srt.mem_cache.pool_host.arena_pool import ArenaMHAHostPool
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.pdflip import arena_write as aw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

LAYERS, H, D, DT = 16, 4, 128, torch.bfloat16                                       # the 27B's attention layers; 1 KiB a token, layer and K or V
CELL = H * D * DT.itemsize
STAGING, SLOTS = 5, 90
SWITCH = "FLLIPER_PDFLIP_ARENA_OWNER_LANE_DMA"
#: attention layers of the stages: 44 / 11 / 9 of the 27B's 64 layers, 36 / 16 / 12, and two that begin and end elsewhere
CUTS = [(11, 2, 3), (9, 4, 3), (1, 14, 1), (5, 5, 6)]
#: as a conversation lies in the arena: a part in a row, a part one here and one there
SPOTS = list(range(40, 80)) + [3, 9, 0, 15, 7, 30, 31, 12]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_ARENA_PAGE_LOAD_MODE", raising=False)
    monkeypatch.delenv("FLLIPER_HICACHE_ARENA_LOAD_BLOCK_QUOTA", raising=False)
    monkeypatch.setattr(ap, "_PAGE_LOAD_N", 0)


def _arena(tmp_path, P):
    return ShmArena(str(tmp_path / f"kv{P}.bin"), 2 * LAYERS * P * CELL, SLOTS)


def _stage(arena, P, first, n):
    p = object.__new__(ArenaMHAHostPool)
    p.layout, p.page_size, p.layer_num, p.head_num, p.head_dim, p.dtype, p.device, p.pin_memory, p.size = "layer_first", P, n, H, D, DT, "cpu", False, STAGING
    p.element_dim, p.can_use_jit = H * D, True
    p.free_slots, p.slot_used = torch.arange(STAGING, dtype=torch.int64), torch.zeros(STAGING, dtype=torch.bool)
    p.kv_buffer = torch.zeros(2, n, STAGING, H, D, dtype=DT)
    p._arena_init_fields()
    spec = CanonicalPageSpec(num_attn_layers=LAYERS, kv_bytes_per_token_per_attn_layer=2 * P * CELL)
    p.bind(arena, CanonicalPageWindow(spec=spec, first_slot=first, num_slots=n).as_extents(), role="kv", pin=False)
    return p


def _fill(pool, seed=7):
    g = torch.Generator().manual_seed(seed)
    pool._page_view.copy_(torch.randint(0, 256, tuple(pool._page_view.shape), generator=g, dtype=torch.uint8))


def _load(pool, P, slots=SPOTS, seed=1, **kw):
    """The pages of ``slots`` into device rows in another order. -> (device buffers, rows)."""
    n = len(slots) * P
    rows = torch.randperm(n + 7, generator=torch.Generator().manual_seed(seed))[:n]
    dev = types.SimpleNamespace(**{f"{x}_buffer": [torch.zeros(n + 7, H, D, dtype=DT) for _ in range(pool.layer_num)] for x in "kv"})
    pool._load_pages_all_layers(dev, torch.tensor(slots, dtype=torch.int64), rows, **kw)
    return dev, rows


def _right(pool, dev, rows, P, first, slots=SPOTS):
    """Every device row is its cell of the arena: K of layer l at l, V half a page on; the other rows are as they were."""
    pv, half = pool._page_view.view(SLOTS, 2 * LAYERS, P, CELL), LAYERS
    for l in range(pool.layer_num):
        for bufs, base in ((dev.k_buffer, 0), (dev.v_buffer, half)):
            got = bufs[l].view(torch.uint8).reshape(bufs[l].shape[0], CELL)
            assert torch.equal(got[rows], pv[slots, base + first + l].reshape(-1, CELL)), (l, base)
            rest = torch.ones(got.shape[0], dtype=torch.bool)
            rest[rows] = False
            assert int(got[rest].sum()) == 0


def _bytes(caplog):
    lines = [r.getMessage() for r in caplog.records if "PDFLIP-ARENA-PAGE-LOAD" in r.getMessage()]
    return [int(re.search(r" bytes=(\d+)", x).group(1)) for x in lines], lines


@pytest.mark.parametrize("P", [1, 4], ids=["a token a page", "four tokens a page"])
@pytest.mark.parametrize("cut", CUTS, ids=str)
def test_the_stages_bring_a_conversation_once_between_them(tmp_path, caplog, monkeypatch, cut, P):
    monkeypatch.setenv("FLLIPER_PDFLIP_ARENA_PAGE_LOAD_MODE", "kernel")               # four tokens a page would go by copies of whole pages
    arena, first, total = _arena(tmp_path, P), 0, 0
    for n in cut:
        pool = _stage(arena, P, first, n)
        if first == 0:
            _fill(pool)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=ap.logger.name):
            dev, rows = _load(pool, P)
        _right(pool, dev, rows, P, first)
        got, lines = _bytes(caplog)
        assert got == [len(SPOTS) * 2 * n * P * CELL], f"a stage with {n} of {LAYERS} layers brought {sum(got) / (len(SPOTS) * 2 * LAYERS * P * CELL):.0%} of the pages: {lines}"
        assert f" own_layers={n} whole_bytes={len(SPOTS) * 2 * LAYERS * P * CELL}" in lines[0]
        total += sum(got)
        first += n
    assert first == LAYERS and total == len(SPOTS) * 2 * LAYERS * P * CELL


@pytest.mark.parametrize("cut", CUTS, ids=str)
def test_on_the_card_by_the_module_the_writes_build(tmp_path, monkeypatch, cut):
    """The gather is built for each element size; another size would be built at the first wake, for minutes."""
    calls = []

    def gather(cache_dst, indices_dst, cache_src, indices_src, *, element_dim=None, unroll=None, block_quota=None):
        calls.append((element_dim, unroll, block_quota, int(indices_src.numel())))
        assert indices_dst.numel() == indices_src.numel() == indices_dst.unique().numel()
        cache_dst.view(-1, element_dim)[indices_dst] = cache_src.view(-1, element_dim)[indices_src]

    monkeypatch.setattr(hc, "transfer_hicache_one_layer_mla", gather)
    arena, first = _arena(tmp_path, 1), 0
    for n in cut:
        pool = _stage(arena, 1, first, n)
        if first == 0:
            _fill(pool)
        own, b = ap.own_layers_of_a_page(pool), 5
        assert own == ((first * CELL, n * CELL), ((LAYERS + first) * CELL, n * CELL))
        stage = torch.zeros((b + 2, 2 * n * CELL), dtype=torch.uint8)
        assert ap._page_block_kernel(pool, stage, torch.tensor(SPOTS[38:38 + b]), b, own) == aw.RUN_ELEMENT_BYTES
        pages = pool._page_view[SPOTS[38:38 + b]]
        assert torch.equal(stage[:b], torch.cat([pages[:, o:o + ln] for o, ln in own], 1)) and int(stage[b:].sum()) == 0
        assert calls.pop() == (aw.RUN_ELEMENT_BYTES, None, aw.write_block_quota(), b * 2 * n) and not calls
        first += n


def test_in_blocks_as_before_and_no_more_memory(tmp_path, monkeypatch):
    """A block is as many pages as before, each as small as its layers."""
    monkeypatch.setattr(ap, "_arena_page_load_block", lambda pb: 7)
    pool, made, real = _stage(_arena(tmp_path, 1), 1, 11, 2), [], torch.empty
    _fill(pool)
    monkeypatch.setattr(ap.torch, "empty", lambda *a, **k: made.append(a[0]) or real(*a, **k))
    dev, rows = _load(pool, 1)
    _right(pool, dev, rows, 1, 11)
    assert made == [(7, 4 * CELL)] * 3                                               # on the device and the two in the host's memory


@pytest.mark.parametrize("why", ["every layer", "switched off", "copies of whole pages"])
def test_whole_pages_as_before(tmp_path, caplog, monkeypatch, why):
    first, n = (0, LAYERS) if why == "every layer" else (11, 2)
    if why == "switched off":
        monkeypatch.setenv(SWITCH, "0")
    pool = _stage(_arena(tmp_path, 1), 1, first, n)
    _fill(pool)
    with caplog.at_level(logging.INFO, logger=ap.logger.name):
        dev, rows = _load(pool, 1, mode="dma" if why == "copies of whole pages" else None)
    _right(pool, dev, rows, 1, first)
    got, lines = _bytes(caplog)
    assert got == [len(SPOTS) * 2 * LAYERS * CELL] and "own_layers" not in lines[0] and "(whole pages, layers split on device)" in lines[0]


def test_from_one_width_to_the_other(tmp_path, monkeypatch):
    """The stages in the host's memory are kept from load to load; the switch may turn in between."""
    pool = _stage(_arena(tmp_path, 1), 1, 13, 3)
    _fill(pool)
    for off in (False, True, False):
        monkeypatch.setenv(SWITCH, "0" if off else "1")
        dev, rows = _load(pool, 1)
        _right(pool, dev, rows, 1, 13)


def test_a_gather_that_fails_goes_on_through_the_host_with_the_same_layers(tmp_path, monkeypatch):
    """The first failure of the kernel puts the pool on copies through the host's memory for good, in the middle of a load too."""
    monkeypatch.setattr(ap, "_arena_page_load_block", lambda pb: 16)
    monkeypatch.setenv("FLLIPER_PDFLIP_ARENA_PAGE_LOAD_MODE", "dma")                   # the one mode that keeps its name without a card
    pool, real, n = _stage(_arena(tmp_path, 1), 1, 11, 2), ap._page_block_dma, [0]
    _fill(pool)

    def refused(*a):
        n[0] += 1
        if n[0] == 2:
            raise RuntimeError("invalid argument")
        return real(*a)

    monkeypatch.setattr(ap, "_page_block_dma", refused)
    dev, rows = _load(pool, 1)
    _right(pool, dev, rows, 1, 11)
    assert pool._page_mode == "cpu" and n[0] == 2
    dev, rows = _load(pool, 1, seed=5)                                               # from now on by the CPU, and the stage's own layers
    _right(pool, dev, rows, 1, 11)
    assert pool._page_stages[0].shape[1] == 4 * CELL


@pytest.mark.parametrize("how", ["a gap in K", "a gap in V", "off the elements", "a small page", "a page of no whole elements"])
def test_layers_that_lie_otherwise_come_with_the_whole_page(how):
    k, v, pb, cell_dim = [2 * CELL, 3 * CELL], [18 * CELL, 19 * CELL], 32 * CELL, D
    if how == "a gap in K":
        k[1] += CELL
    elif how == "a gap in V":
        v[1] += CELL
    elif how == "off the elements":                                                # a rank with 5 of 8 heads: 640 bytes
        cell_dim, k, v = 80, [0, 640], [8192, 8192 + 640]
    elif how == "a small page":
        cell_dim, k, v, pb = 16, [0, 128], [2048, 2176], 4096
    else:
        pb += 8
    pool = types.SimpleNamespace(_page_bytes=pb, _k_offs_b=k, _v_offs_b=v, head_num=H, head_dim=cell_dim, dtype=DT)
    assert ap.own_layers_of_a_page(pool) is None
    good = types.SimpleNamespace(_page_bytes=32 * CELL, _k_offs_b=[2 * CELL, 3 * CELL], _v_offs_b=[18 * CELL, 19 * CELL], head_num=H, head_dim=D, dtype=DT)
    assert ap.own_layers_of_a_page(good) == ((2 * CELL, 2 * CELL), (18 * CELL, 2 * CELL))


@pytest.mark.parametrize("mode", ["kernel", "dma"])
@pytest.mark.parametrize("cut", [(33, 9, 6), (27, 12, 9)], ids=["44 / 11 / 9 layers", "36 / 16 / 12 layers"])
def test_the_states_of_the_linear_layers_too(tmp_path, caplog, monkeypatch, cut, mode):
    from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec, conv_extents, temporal_extents
    from flliper.srt.mem_cache.pool_host import arena_mamba_pool as am

    monkeypatch.setenv("FLLIPER_PDFLIP_ARENA_PAGE_LOAD_MODE", mode)
    spec = MambaBlobSpec(num_layers=48, num_heads=2, head_dim=2, state_size=2, conv_dim=6, conv_width=2, key_dim=2, value_dim=2, units=2, temporal_itemsize=2, conv_itemsize=2)
    arena, slots, rows, first, total = ShmArena(str(tmp_path / "states.bin"), spec.total_bytes, 6), [4, 1], [2, 0], 0, 0
    t_ext, c_ext = temporal_extents(spec, [1], 0), conv_extents(spec, [1], 0)
    for n in cut:
        p = object.__new__(am.ArenaMambaPoolHost)
        p.size, p.page_size, p.layout, p.device, p.pin_memory, p.num_mamba_layers = 2, 1, "layer_first", "cpu", False, n
        p.temporal_state_shape, p.temporal_state_elem_size, p.conv_state_shapes, p.temporal_dtype, p.conv_dtype = (2, 2, 2), 8, [(6, 2)], DT, DT
        p._arena_init_fields()
        p.bind(arena, spec.total_bytes, (spec, [1], 0, first, first + n), pin=False)
        if first == 0:
            p._slot_view.copy_(torch.randint(0, 256, tuple(p._slot_view.shape), generator=torch.Generator().manual_seed(5), dtype=torch.uint8))
        cache = types.SimpleNamespace(temporal=[torch.zeros(3, 2, 2, 2, dtype=DT) for _ in range(n)], conv=[[torch.zeros(3, 6, 2, dtype=DT) for _ in range(n)]])
        monkeypatch.setattr(am, "_STATE_LOAD_N", 0)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=am.logger.name):
            p._load_states_all_layers(types.SimpleNamespace(mamba_cache=cache), torch.tensor(slots), torch.tensor(rows))
        got = int(re.search(r"PDFLIP-ARENA-STATE-LOAD n=1 slots=2 own_bytes=(\d+)", caplog.text).group(1))
        assert got * 48 == len(slots) * spec.total_bytes * n
        total += got
        for l in range(n):
            for s, r in zip(slots, rows):
                want = torch.cat([p._slot_view[s, o:o + ln] for o, ln in [t_ext[first + l], *c_ext[3 * (first + l):3 * (first + l) + 3]]])
                assert torch.equal(torch.cat([x[r].reshape(-1).view(torch.uint8) for x in (cache.temporal[l], cache.conv[0][l])]), want), (first + l, s)
        first += n
    assert first == 48 and total == len(slots) * spec.total_bytes
