"""formhp-hang1135-1030: the device expert map may never point into arena rows the unmap takes away.

formb206 (gpucore.715, cuda-gdb): the Marlin MoE decode on the 5090 faulted reading row ~122 of a w13 arena,
right after a lend to k=122. Every planner reads the numpy MIRROR; the kernel reads the DEVICE map. Pinned here, no CUDA:

  * ``apply_cells`` writes one cell per (layer, expert), the LAST of the record (the mirror's order semantics) -- three
    separate index_put with a duplicate index leave the winner undefined on CUDA (mutant: no dedupe -> red);
  * the UNMAP-GUARD right before ``arena.set_rows`` sets a device cell that diverged from the mirror back to the mirror's
    value, before the rows lose their pages (mutant: guard off -> the device still points into the unmapped tail -> red);
  * a mirror host cell at/above its layer's row bound refuses the unmap by name.
"""

from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np
import pytest
import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe import formhp_control as fc

_spec = importlib.util.spec_from_file_location(
    "kv_elastic_1026_helpers", os.path.join(os.path.dirname(__file__), "test_formhp_kv_elastic_1026.py"))
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
H, C = ke.TIER_HOST, ke.TIER_CPU


def test_dedupe_last_keeps_last_cell_per_expert_in_order():
    cells = np.array([[0, 9, H, 5, -1], [1, 2, H, 0, -1], [0, 9, C, -1, 0], [0, 3, H, 1, -1]], np.int32)
    out = fc.dedupe_last(cells)
    assert out.tolist() == [[1, 2, H, 0, -1], [0, 9, C, -1, 0], [0, 3, H, 1, -1]]
    uniq = np.array([[0, 1, H, 0, -1], [0, 2, H, 1, -1]], np.int32)
    assert fc.dedupe_last(uniq) is uniq


class _Rec:
    def __init__(self, dtype):
        self.device = torch.device("cpu")
        self.dtype = dtype
        self.idx = []

    def __setitem__(self, idx, val):
        self.idx.append(tuple(i.tolist() for i in idx))


@pytest.mark.parametrize("non_blocking", [False, True])
def test_apply_cells_never_hands_index_put_a_duplicate(non_blocking):
    tm = type("TM", (), {})()
    tm.num_layers, tm.num_experts = 2, 12
    tm.tier_of, tm.slot_of, tm.cpu_row = _Rec(torch.uint8), _Rec(torch.int16), _Rec(torch.int32)
    cells = np.array([[0, 9, H, 5, -1], [0, 9, C, -1, 0]], np.int32)
    fc.apply_cells(tm, cells, non_blocking=non_blocking)
    for rec in (tm.tier_of, tm.slot_of, tm.cpu_row):
        layers, experts = rec.idx[0]
        assert len(set(zip(layers, experts))) == len(layers) == 1


def test_unmap_guard_repairs_a_diverged_device_cell(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_UNMAP_GUARD", raising=False)
    w = _h._world()
    # the device says expert 9 of layer 0 sits on the host in row 5; the mirror (what every planner reads) says CPU row 0
    w.live.tier_of[0][9] = H
    w.live.slot_of[0][9] = 5
    with caplog.at_level(logging.ERROR):
        ch = w.ex.grow(7000)  # 6 -> 3 rows: rows 3..5 lose their pages
    assert ch.k_to == 3
    for l in range(w.L):
        host = w.live.tier_of[l] == H
        assert int(w.live.slot_of[l][host].max()) < 3, "the device map points into the unmapped tail"
    assert np.array_equal(w.mirror.tier_of, w.live.tier_of.numpy()) and np.array_equal(w.mirror.slot_of, w.live.slot_of.numpy())
    assert "MAP-DIVERGENCE" in caplog.text and "L0/e9" in caplog.text
    assert any(((p[:, 0] == 0) & (p[:, 1] == 9) & (p[:, 2] == C)).any() for p in w.pub)  # the repair went to the peers too


def test_unmap_guard_refuses_when_the_mirror_itself_is_over_the_bound(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_UNMAP_GUARD", raising=False)
    w = _h._world()
    w.mirror.tier_of[0][9], w.mirror.slot_of[0][9], w.mirror.cpu_row[0][9] = H, 5, -1
    w.live.tier_of[0][9], w.live.slot_of[0][9], w.live.cpu_row[0][9] = H, 5, -1
    with pytest.raises(RuntimeError, match="UNMAP-GUARD refuses the unmap to k=3"):
        w.ex._unmap_guard(3)


def test_unmap_guard_notaus(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_UNMAP_GUARD", "0")
    w = _h._world()
    w.mirror.tier_of[0][9], w.mirror.slot_of[0][9] = H, 5
    w.ex._unmap_guard(3)  # off: no read, no refusal
