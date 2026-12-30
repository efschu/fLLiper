# Reviewer repros (review nanfix_1104) -- red = the gap is present.
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from test_formhp_nanlong_1104 import _engine, nr, nz, sc  # noqa: E402,F401


def test_rv_n1_a_slot_corrupted_again_after_its_rescue_is_confirmed_again(nr):
    """SLOT-SWEEP keeps ``_SWEEP['seen']`` for the whole boot: once (layer, expert, slot) was confirmed and rescued (the slot reads finite
    again), a SECOND corruption of the same triple is never confirmed -- the defective slot goes live (danger direction)."""
    blk = nz._block(4)
    E = int(blk.gs13.shape[0])
    tables = SimpleNamespace(tier_of=np.full((1, E), sc.TIER_HOST, np.int64), slot_of=np.arange(E, dtype=np.int64).reshape(1, E))
    blocks = {0: blk}
    assert nr.sweep_live_host_slots(tables, blocks, "a") == []
    blk.gs2[2] = float("nan")
    assert [(c[0], c[1], c[3]) for c in nr.sweep_live_host_slots(tables, blocks, "b")] == [(0, 2, 2)]
    blk.gs2[2] = 1.0                                   # rescued: the slot reads finite again
    assert nr.sweep_live_host_slots(tables, blocks, "c") == []
    blk.gs2[2] = float("nan")                          # corrupted again later
    assert [(c[0], c[1], c[3]) for c in nr.sweep_live_host_slots(tables, blocks, "d")] == [(0, 2, 2)]
