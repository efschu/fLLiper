# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-STATE-SPREAD): a recurrent state goes into its host slot with all workers of the copy kernel, not with one.

Start 16e, 24.12.2026: every state an eviction wrote to the host took 115 to 130 ms for 115 MB, the compute stream of the 5090 stood for it (PDFLIP-MAMBA-FENCE). The kernel shares its indices out among
its workers and the states were the indices: one state, one worker. The pieces are the indices now.

What runs here is the server's own pool on a real arena; the kernel is hicache.cuh's loop, worker by worker, in Python (test_the_kernel_is_the_one_played_here holds the two together)."""
import collections
import ctypes
import os
import random
import re
import shutil
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import flliper.jit_kernel.hicache as HC
from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec
from flliper.srt.mem_cache.pool_host import arena_mamba_pool as AM
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.pdflip import arena_write as AW

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

L, HEADS, HD, SS, KEY, ROWS, STAGING, SLOTS = 3, 4, 16, 16, 256, 7, 3, 6      # a temporal row of 4 KiB, conv segments of 256 channels


class Kernel:
    """HiCacheKernel<element, unroll, quota, 1024>::run_all_mla: the blocks it starts, the indices each worker takes, all pseudo-layers for each of them."""

    def __init__(self):
        self.load, self.calls, self.spoil = collections.Counter(), [], None

    def __call__(self, *, ptr_dst, indices_dst, ptr_src, indices_src, cache_src_stride_bytes, cache_dst_stride_bytes, element_size, block_quota):
        quota = block_quota or HC.DEFAULT_BLOCK_QUOTA
        per_block = 1024 // (32 // HC._default_unroll(element_size))
        length, blocks = int(indices_src.numel()), min(-(-int(indices_src.numel()) // per_block), quota)
        assert indices_dst.numel() == length and ptr_dst.numel() == ptr_src.numel() and ptr_dst.dtype == ptr_src.dtype == torch.uint64
        assert indices_dst.dtype == indices_src.dtype == torch.int64
        self.calls.append((length, int(ptr_src.numel()), blocks))
        dst, src, i_d, i_s = ptr_dst.tolist(), ptr_src.tolist(), indices_dst.tolist(), indices_src.tolist()
        for w in random.sample(range(per_block * blocks), per_block * blocks):      # (no order among workers)
            for i in range(w, length, per_block * quota):
                for d, s in zip(dst, src):
                    if self.spoil is None or not self.spoil(w, i):
                        ctypes.memmove(d + i_d[i] * cache_dst_stride_bytes, s + i_s[i] * cache_src_stride_bytes, element_size)
                    self.load[w] += element_size


class _Backend:
    def __init__(self, arena, total):
        self._arena, self.canonical_mamba_blob = arena, types.SimpleNamespace(total_bytes=total)

    def _arena_for(self, total):
        return self._arena

    def _get_suffixed_key(self, k):
        return f"{k}.sfx"

    def _log_key(self, pool, k):
        return f"{k}.{pool.value if hasattr(pool, 'value') else pool}"

    def _arena_evict_to_disk(self, arena, want):
        return 0


def _pool(tmp_path, width, name="mamba.bin"):
    spec = MambaBlobSpec(num_layers=L, num_heads=HEADS, head_dim=HD, state_size=SS, conv_dim=3 * KEY, conv_width=width, key_dim=KEY, value_dim=KEY, units=HEADS, temporal_itemsize=4, conv_itemsize=2)
    arena = ShmArena(str(tmp_path / name), spec.temporal_bytes + spec.conv_bytes, SLOTS)
    p = object.__new__(AM.ArenaMambaPoolHost)
    p.size, p.page_size, p.layout, p.device, p.pin_memory, p.num_mamba_layers = STAGING, 1, "layer_first", "cpu", False, L
    p.temporal_state_shape, p.temporal_state_elem_size = (HEADS, HD, SS), HEADS * HD * SS
    p.conv_state_shapes, p.conv_state_elem_sizes = [(3 * KEY, width)], [3 * KEY * width]
    p.temporal_dtype, p.conv_dtype, p.dtype = torch.float32, torch.float16, torch.float16
    p.free_slots = torch.arange(STAGING, dtype=torch.int64)
    p.temporal_buffer = torch.zeros(L, STAGING, HEADS, HD, SS)
    p.conv_buffer = [torch.zeros(L, STAGING, 3 * KEY, width, dtype=torch.float16)]
    p._arena_init_fields()
    p._pdflip_parts = (spec, [1], 0, 0, L)
    assert p.ensure_bound(_Backend(arena, spec.temporal_bytes + spec.conv_bytes))
    for s in range(SLOTS):      # what nobody writes must stay
        arena.slot_view(s, arena.slot_bytes)[:] = bytes([0xA0 + s]) * int(arena.slot_bytes)
    return p, arena


def _states(width):
    """The card's states: any bits, not numbers that are close to each other (NaN among them)."""
    rng = np.random.default_rng(1224)
    t = torch.from_numpy(rng.integers(0, 256, L * ROWS * HEADS * HD * SS * 4, dtype=np.uint8)).view(torch.float32).view(L, ROWS, HEADS, HD, SS)
    c = torch.from_numpy(rng.integers(0, 256, L * ROWS * 3 * KEY * width * 2, dtype=np.uint8)).view(torch.float16).view(L, ROWS, 3 * KEY, width)
    return types.SimpleNamespace(mamba_cache=types.SimpleNamespace(temporal=t, conv=[c]), num_mamba_layers=L, size=ROWS)


def _all(arena):
    return b"".join(bytes(arena.slot_view(s, arena.slot_bytes)) for s in range(SLOTS))


@pytest.fixture
def desk(monkeypatch):
    k = Kernel()
    monkeypatch.setattr(HC, "transfer_hicache_all_layer_mla", k)
    monkeypatch.setattr(AM, "_kernel_on", lambda dev: True)
    monkeypatch.setattr(AM, "_pinned_to", lambda t, dev: t.to(dev))
    monkeypatch.setattr(AM.ArenaMambaPoolHost, "_mamba_kernel_n", 0, raising=False)      # (the line comes at the first eight writes of a process)
    monkeypatch.delenv(AW.STATE_SPREAD_ENV, raising=False)
    monkeypatch.delenv(AW.MAMBA_MODE_ENV, raising=False)
    return k


def _write(tmp_path, monkeypatch, name, width, rows, way):
    """``rows`` of the card into slots of a fresh arena -> (the whole arena, the pool, the slots)"""
    monkeypatch.setenv(AW.MAMBA_MODE_ENV, "copy" if way == "copy" else "kernel")
    monkeypatch.setenv(AW.STATE_SPREAD_ENV, "0" if way == "layers" else "1")
    p, arena = _pool(tmp_path, width, name)
    host = p.alloc_write([f"h{i}" for i in range(len(rows) + 1)])[1:].flip(0)      # slots out of order, the first one left alone
    p.backup_from_device_all_layer(_states(width), host, torch.tensor(rows), "direct")
    return _all(arena), p, host


@pytest.mark.parametrize("rows", [[4], [6, 0, 3]], ids=["one state", "three at once"])
def test_every_byte_is_where_the_copy_puts_it(tmp_path, monkeypatch, desk, rows):
    want, _p, _h = _write(tmp_path, monkeypatch, "copy.bin", 2, rows, "copy")
    assert not desk.calls
    assert want.count(bytes([0xA0]) * 4096)                                              # ... and slots nobody wrote are as they were
    for way in ("items", "layers"):
        desk.calls.clear()
        got, p, _h = _write(tmp_path, monkeypatch, f"{way}.bin", 2, rows, way)
        assert got == want, way
        pieces = L * (4 + 3)                                                             # 4 KiB of temporal and three segments of 1 KiB a layer
        assert desk.calls == ([(pieces, 1, 1)] * len(rows) if way == "items" else [(len(rows), L * 4, 1), (len(rows), L * 3, 1)])
        assert not getattr(p, "_mamba_kernel_off", False) and not getattr(p, "_state_items_off", False)


@pytest.mark.parametrize("rows", [[4], [6, 0, 3]], ids=["one state", "three at once"])
def test_a_state_that_is_no_whole_number_of_pieces_is_copied(tmp_path, monkeypatch, desk, rows):
    """Segments of 1 536 bytes: the kernel moves whole KiB only, the copy path takes the state, whatever the switch says."""
    want, _p, _h = _write(tmp_path, monkeypatch, "copy.bin", 3, rows, "copy")
    for way in ("items", "layers"):
        got, _p, _h = _write(tmp_path, monkeypatch, f"{way}.bin", 3, rows, way)
        assert got == want and not desk.calls


def test_the_second_write_and_a_load_back(tmp_path, monkeypatch, desk):
    """The plan of the first write serves the next ones; what was written comes back as it was."""
    monkeypatch.setenv(AW.STATE_SPREAD_ENV, "1")
    p, arena = _pool(tmp_path, 2)
    dev, back = _states(2), _states(2)
    back.mamba_cache.temporal, back.mamba_cache.conv = torch.zeros_like(back.mamba_cache.temporal), [torch.zeros_like(back.mamba_cache.conv[0])]
    for n, row in enumerate((5, 1, 5)):
        host = p.alloc_write([f"h{n}"])
        p.backup_from_device_all_layer(dev, host, torch.tensor([row]), "direct")
        assert p.complete_write(host) == 1
        for l in range(L):
            p.load_to_device_per_layer(back, host, torch.tensor([row]), l, "direct")
            for a, b in ((back.mamba_cache.temporal[l][row], dev.mamba_cache.temporal[l][row]), (back.mamba_cache.conv[0][l][row], dev.mamba_cache.conv[0][l][row])):
                assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    assert len(desk.calls) == 3 and len(p._mamba_kern_plans) == 1


def _qwen_state():
    """The pieces of one state of the Qwen: 36 layers, a slot of 115 458 048 bytes."""
    temporal, conv = 3 << 20, 20480
    pieces, d, s = [], 0x7F00_0000_1000, 0x2_0000_0000
    for l in range(36):
        pieces.append((temporal, d + l * temporal, s + l * temporal * 138, temporal))
        pieces += [(conv, d + 36 * temporal + (3 * l + j) * conv, s + (1 << 34) + l * 138 * 3 * conv + j * conv, 3 * conv) for j in range(3)]
    kern, rest = AW.split_pieces(pieces, 1024)
    assert not rest and sum(p[0] for p in pieces) == 115458048
    return kern


def test_one_state_keeps_every_worker_busy():
    """Counted over the launcher's own shares: 1 worker of 1024 before, all of them now, none with more than one piece more than another."""
    kern = _qwen_state()
    per_block, quota = 1024 // (32 // HC._default_unroll(1024)), AW.write_block_quota({})
    busy = lambda length: min(-(-length // per_block), quota) * per_block if length >= per_block * quota else length   # noqa: E731
    assert per_block * quota == 1024 and len(kern) == 112752
    assert busy(1) == 1 and busy(len(AW.state_items(kern, 115458048).src_off)) == 1024
    share = collections.Counter(i % 1024 for i in range(len(kern)))
    assert max(share.values()) - min(share.values()) <= 1


def test_the_addresses_are_the_pieces_own_for_any_row_and_slot():
    """No index overflows when the arena grows: slot 4000 lies 462 GB behind the first."""
    kern = _qwen_state()
    it = AW.state_items(kern, 115458048)
    for a in (it.dst_off, it.src_off):
        assert a.dtype == np.int64 and (a >= 0).all()
    assert [(a, b) for a, b, _u in it.src_runs] == [(0, 2160), (2160, 112752)]                         # conv, temporal: a run a stride, nothing between them
    for row, slot in ((0, 0), (137, 15), (99, 4000)):
        dst = it.dst_base + (it.dst_off + slot * it.dst_slot) * it.dst_unit
        src = it.src_off.copy()
        for a, b, units in it.src_runs:
            src[a:b] += row * units
        src = it.src_base + src * it.src_unit
        assert sorted(zip(dst.tolist(), src.tolist())) == sorted((d + slot * 115458048, s + row * stride) for _e, d, s, stride in kern)
    with pytest.raises(ValueError):
        AW.state_items([], 1024)


@pytest.mark.parametrize("fault", ["a piece is left out", "a worker is left out"])
def test_a_wrong_first_write_is_seen_and_written_again(tmp_path, monkeypatch, desk, caplog, fault):
    """The boot's first write by items is read back. Differs one byte, the slot is written the way of before and that way stays."""
    want, _p, _h = _write(tmp_path, monkeypatch, "copy.bin", 2, [4], "copy")
    first = [True]

    def spoil(w, i):
        return first[0] and (i == 20 if fault == "a piece is left out" else w == 7)

    desk.spoil = spoil
    orig = AM.ArenaMambaPoolHost._state_write_layers

    def layers(self, *a, **k):
        first[0] = False
        return orig(self, *a, **k)

    monkeypatch.setattr(AM.ArenaMambaPoolHost, "_state_write_layers", layers)
    with caplog.at_level("INFO"):
        got, p, _h = _write(tmp_path, monkeypatch, "items.bin", 2, [4], "items")
    assert got == want and p._state_items_off and "FORMHP-STATE-SPREAD PROOF FAILED: 1 of 3 layers" in caplog.text and "way=layers" in caplog.text
    desk.calls.clear()
    p.backup_from_device_all_layer(_states(2), p.alloc_write(["next"]), torch.tensor([2]), "direct")
    assert [c[1] for c in desk.calls] == [L * 4, L * 3]


def test_the_card_refuses_the_items(tmp_path, monkeypatch, desk, caplog):
    """No room for the indices, or a kernel that does not take them: the way of before, not the copy path, which holds the scheduler thread."""
    want, _p, _h = _write(tmp_path, monkeypatch, "copy.bin", 2, [4, 1], "copy")

    def refuse(**k):
        if k["ptr_src"].numel() == 1:
            raise RuntimeError("CUDA out of memory")
        return desk(**k)

    monkeypatch.setattr(HC, "transfer_hicache_all_layer_mla", refuse)
    got, p, _h = _write(tmp_path, monkeypatch, "items.bin", 2, [4, 1], "items")
    assert got == want and p._state_items_off and not getattr(p, "_mamba_kernel_off", False)
    assert "FORMHP-STATE-SPREAD failed (RuntimeError: CUDA out of memory): one worker a state from now on" in caplog.text


def test_the_proof_runs_once_and_says_so(tmp_path, monkeypatch, desk, caplog):
    proofs = []
    orig = AM.ArenaMambaPoolHost._state_write_proof
    monkeypatch.setattr(AM.ArenaMambaPoolHost, "_state_write_proof", lambda self, *a: proofs.append(1) or orig(self, *a))
    monkeypatch.setenv(AW.STATE_SPREAD_ENV, "1")
    p, _arena = _pool(tmp_path, 2)
    with caplog.at_level("INFO"):
        for n in range(3):
            p.backup_from_device_all_layer(_states(2), p.alloc_write([f"h{n}"]), torch.tensor([n]), "direct")
    assert proofs == [1] and caplog.text.count("FORMHP-STATE-SPREAD PROOF PASSED: 1 state(s), 3 layers each") == 1
    assert re.search(r"PDFLIP-MAMBA-WRITE n=\d+ states=1 pieces=12 launches=1 mode=kernel way=items .*card\[", caplog.text)


def test_turned_in_the_running_server_both_ways_write_the_same(tmp_path, monkeypatch, desk, caplog):
    p, arena = _pool(tmp_path, 2)
    dev, got = _states(2), []
    monkeypatch.setattr(AM.ArenaMambaPoolHost, "_mamba_kernel_n", 20)      # (behind the first eight only a turn is said)
    for n, on in enumerate(("1", "0", "1")):
        monkeypatch.setenv(AW.STATE_SPREAD_ENV, on)
        host = p.alloc_write([f"h{n}"])
        with caplog.at_level("INFO"):
            p.backup_from_device_all_layer(dev, host, torch.tensor([3]), "direct")
        got.append(bytes(arena.slot_view(int(host[0]) - STAGING, arena.slot_bytes)))
    assert re.findall(r"PDFLIP-MAMBA-WRITE n=(\d+) .*?way=(\w+)", caplog.text) == [("22", "layers"), ("23", "items")]
    assert got[0] == got[1] == got[2] and [c[1] for c in desk.calls] == [1, L * 4, L * 3, 1]


def test_the_kernel_is_the_one_played_here():
    src = open(os.path.join(os.path.dirname(HC.__file__), "csrc", "kvcacheio", "hicache.cuh")).read()
    body = src[src.index("void hicache_transfer_all_layer("):]
    body = body[:body.index("template <int64_t kElementSize")]
    assert "constexpr uint32_t kNumWorkers = kWorkersPerBlock * kBlockQuota;" in body and "constexpr uint32_t kNumThreads = kWarpThreads / kUnroll;" in body
    assert body.index("for (uint32_t i = work_id; i < length; i += kNumWorkers)") < body.index("for (uint32_t layer = 0; layer < num_layers; ++layer)")
    launch = src[src.index("static void run_all_mla("):]
    assert "std::min(div_ceil(length, kWorkersPerBlock), kBlockQuota)" in launch
