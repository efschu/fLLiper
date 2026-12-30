# SPDX-License-Identifier: Apache-2.0
"""formhp-pffp4first-1030: the 5090 resident prefill (PFFP4 over a ggml scratch, formhp_exprec.pffp4_resident) converts only the
arena rows that are MEMORY.

Defect (formb197, formb199b, GPU coredumps gpucore.704 / gpucore.768): rank 0 died on the first PFFP4 call with
``_convert_weight_kernel`` LDG.E.U8 "Device Unknown Exception" (nvfp4_expert_layout_kernels.py:178), one second after
``FORMHP-KVELASTIC grow ... arena_mib=-1272 / -3716`` had unmapped the host arena's tail rows for the chunk room
(``ArenaRows.set_rows`` -> tms_set_spans). ``pffp4_resident`` walked ``range(0, block.num_experts)`` -- the BOOT row count, the
tensors keep their shape -- and read the unmapped rows.

CPU only: the real ``ArenaRows`` drives a fake span map (it records what ``set_rows`` maps), a fake PFFP4 engine, and the ggml
conversion is replaced by a recorder that fails on any slot beyond the mapped bytes.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import pytest
import torch

from flliper.srt import formhp_kv_elastic as fke
from flliper.srt.layers.moe import formhp_exprec as xp
from flliper.srt.pdflip import d_seat_vram as V

ROW_BYTES = 4096
GRANULE = 4096  # one row per granule: the mapped prefix is exactly the row count
H = 128


class _Spans:
    """Fake memory-saver span map: remembers the mapped byte end per allocation."""

    available = True

    def __init__(self):
        self.end: Dict[int, int] = {}

    def set_spans(self, ptr, spans, now=True):
        self.end[int(ptr)] = max((int(b) for _, b in spans), default=0)
        return 0


class _FakeW13:
    """Stands for the arena's CUDA w13 tensor: only identity (data_ptr) and placement matter to the bound."""

    is_cuda = True

    def __init__(self, ptr: int, rows: int):
        self._ptr = int(ptr)
        self.shape = (rows, H // 16, 4 * 64)

    def data_ptr(self) -> int:
        return self._ptr


@dataclasses.dataclass
class _Block:
    w13: _FakeW13
    rows: int
    hidden: int = H

    @property
    def num_experts(self) -> int:
        return self.rows


class _Engine:
    def __init__(self):
        self.waves: List[Tuple[torch.Tensor, int]] = []

    def begin(self, h):
        pass

    def end(self):
        pass

    def ptrs_of(self, t, n):
        return t

    def wave(self, out, local, w32, gu, dn, tails, n):
        self.waves.append((local.clone(), int(n)))


def _arena(layers: Dict[int, int], spans: _Spans, ptr_base: int = 1 << 40):
    """ArenaRows over ``layers`` = {layer ordinal: boot rows}, every field elastic; returns (arena, {layer: w13 ptr})."""
    tensors = []
    w13 = {}
    for li, (layer, rows) in enumerate(sorted(layers.items())):
        for fi, (short, _attr) in enumerate(fke.ARENA_FIELDS):
            ptr = ptr_base + (li * 8 + fi) * (1 << 30)
            geom = V.RowTensorGeom(f"L{layer}.{short}", rows, rows, ROW_BYTES, rows * ROW_BYTES)
            tensors.append(fke._RowTensor(layer, short, ptr, geom, True))
            if short == "w13":
                w13[layer] = ptr
    arena = fke.ArenaRows(tensors, max(layers.values()), GRANULE, spans)
    assert arena.set_rows(arena.rows_on) == 0  # boot: everything mapped
    return arena, w13


@pytest.fixture
def rig(monkeypatch):
    spans = _Spans()
    arena, w13 = _arena({3: 120, 7: 96}, spans)
    ex = type("Ex", (), {})()
    ex.arena = arena
    monkeypatch.setitem(fke._INSTALLED, "ex", ex)
    eng = _Engine()
    monkeypatch.setattr(xp, "_pffp4_engine", lambda dev: eng)
    converted: List[Tuple[int, int, int]] = []

    def scratch(block, ids):
        ids = list(ids)
        ptr = int(block.w13.data_ptr())
        mapped_rows = spans.end.get(ptr, block.num_experts * ROW_BYTES) // ROW_BYTES
        bad = [i for i in ids if i >= mapped_rows]
        if bad:  # what the card answered with an MMU fault
            raise AssertionError(f"converted unmapped arena rows {bad[:4]}... of {mapped_rows} mapped (w13 {ptr:#x})")
        converted.append((ptr, ids[0], ids[-1]))
        n = len(ids)
        return torch.zeros(n, 1), torch.zeros(n, 1), torch.zeros(n, 4)

    monkeypatch.setattr(xp, "ggml_gate_up_scratch", scratch)
    getattr(xp, "_ARENA_LAYER_OF", {}).clear()
    yield spans, arena, w13, eng, converted
    getattr(xp, "_ARENA_LAYER_OF", {}).clear()


def _call(block, slots):
    T, k = slots.shape
    h = torch.zeros(T, H)
    w = torch.ones(T, k)
    return xp.pffp4_resident(h, block, slots, w, wave=32)


def test_grow_unmap_then_first_pffp4_call_reads_only_mapped_rows(rig):
    """The formb197/199b sequence: KV-elastic grow lends the chunk room (tail rows unmapped), THEN the first prefill chunk."""
    spans, arena, w13, eng, converted = rig
    blk = _Block(_FakeW13(w13[3], 120), 120)
    assert arena.set_rows(arena.rows_on - 34) == 0  # 'slots_per_layer=504->470'-style grow: 34 rows off every layer
    mapped = arena.rows_of(3, arena.rows_on)
    assert mapped == 86 and spans.end[w13[3]] == 86 * ROW_BYTES
    slots = torch.tensor([[0, 85], [40, 2]], dtype=torch.int32)
    out = _call(blk, slots)  # the old walk over range(0, 120) raised in the recorder (= the device fault)
    assert out is not None and tuple(out.shape) == (2, H)
    assert max(hi for _, _, hi in converted) == mapped - 1
    assert sum(n for _, n in eng.waves) == mapped


def test_lane_beyond_the_bound_contributes_nothing(rig):
    spans, arena, w13, eng, converted = rig
    blk = _Block(_FakeW13(w13[7], 96), 96)
    assert arena.set_rows(arena.rows_on - 40) == 0
    mapped = arena.rows_of(7, arena.rows_on)
    slots = torch.tensor([[mapped, 0], [95, mapped - 1]], dtype=torch.int32)
    _call(blk, slots)
    # every wave's local id of a lane at/after the bound is -1 (no expert lives there: its holder was demoted before the unmap)
    for local, _n in eng.waves:
        assert int(local[0, 0]) == -1 and int(local[1, 0]) == -1


def test_whole_arena_without_a_grow_is_unchanged(rig):
    spans, arena, w13, eng, converted = rig
    blk = _Block(_FakeW13(w13[3], 120), 120)
    _call(blk, torch.tensor([[0, 119]], dtype=torch.int32))
    assert [(lo, hi) for _, lo, hi in converted] == [(0, 31), (32, 63), (64, 95), (96, 119)]


def test_shrink_maps_rows_back_and_the_bound_follows(rig):
    spans, arena, w13, eng, converted = rig
    blk = _Block(_FakeW13(w13[3], 120), 120)
    assert arena.set_rows(arena.rows_on - 60) == 0
    assert xp.mapped_slots(blk) == 60
    assert arena.set_rows(arena.rows_on + 20) == 0
    assert xp.mapped_slots(blk) == 80


def test_blocks_outside_the_elastic_host_arena_are_whole(rig, monkeypatch):
    spans, arena, w13, eng, converted = rig
    assert arena.set_rows(arena.rows_on - 30) == 0
    assert xp.mapped_slots(_Block(_FakeW13(0xdead0000, 64), 64)) == 64  # a select() copy / peer / cold-ring block
    cpu = _Block(_FakeW13(w13[3], 120), 120)
    cpu.w13.is_cuda = False
    assert xp.mapped_slots(cpu) == 120
    monkeypatch.setitem(fke._INSTALLED, "ex", None)  # KV-elastic off: nothing is ever unmapped
    assert xp.mapped_slots(_Block(_FakeW13(w13[3], 120), 120)) == 120


def test_non_elastic_layer_keeps_its_rows(monkeypatch):
    """A layer whose fields stayed whole (no saver allocation / live slack) is never unmapped: its bound is the boot count."""
    spans = _Spans()
    geom = V.RowTensorGeom("L1.w13", 50, 50, ROW_BYTES, 50 * ROW_BYTES)
    tensors = [fke._RowTensor(1, s, (1 << 41) + i * (1 << 30), geom, False) for i, (s, _a) in enumerate(fke.ARENA_FIELDS)]
    arena = fke.ArenaRows(tensors, 50, GRANULE, spans)
    ex = type("Ex", (), {})()
    ex.arena = arena
    monkeypatch.setitem(fke._INSTALLED, "ex", ex)
    getattr(xp, "_ARENA_LAYER_OF", {}).clear()
    arena.rows_on = 20
    assert xp.mapped_slots(_Block(_FakeW13(1 << 41, 50), 50)) == 50
    getattr(xp, "_ARENA_LAYER_OF", {}).clear()
