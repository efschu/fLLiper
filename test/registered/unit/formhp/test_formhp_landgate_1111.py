"""formhp-landgate-1111 (K1, coherence): the peer's LAND must gate the SOURCE row's scale words before _copy_in, not just the header
identity. An overwriter that hits only the payload lands zeros in the spare slot after the host gate; the decode would compute with it
after the COMMIT. The peer-side scale gate (numpy, swap thread) raises -> NACK + drop. Mutant: the gate removed -> the zero row is copied.
"""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

TIER_PEER1 = sc.TIER_PEER1


def _world(poison=True):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, 8, 4)
    mb = sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, 8, 4)
    blk = nz._block(1)
    layer, expert, job, k = 0, 4, 7, 0
    mb.put_block_run(0, sc.DOWN, k, job, layer, [expert], blk, [0])   # valid header + finite gs
    if poison:
        row = mb.rows(0, sc.DOWN, k, 1)
        for f in ("gs13", "gs2"):
            off, nb = codec.offsets[f]
            row[0, sc._HDR_BYTES + off:sc._HDR_BYTES + off + nb] = 0                                   # the overwriter hits ONLY the payload
    L, E = 1, 8
    tier_of = torch.zeros((L, E), dtype=torch.int8)                    # no expert on the peer tier -> the dest slot is a spare
    slot_of = torch.arange(E, dtype=torch.int32).reshape(L, E)
    tier_map = types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of)
    arenas = types.SimpleNamespace(blocks={layer: blk})
    p = sc.PeerSwapData(mb, arenas, TIER_PEER1, 0, tier_map)
    cells = np.array([[layer, expert, TIER_PEER1, 5, k]], np.int64)    # k < BAR_K0 -> mailbox todo
    return p, cells, job


def test_land_gates_a_payload_only_overwrite():
    p, cells, job = _world(poison=True)
    with pytest.raises((sc.ScaleNonfiniteError, sc.ZeroGlobalsError)):
        p.land(cells, job)                                             # the peer gate finds the zero gs before _copy_in
    assert (job, 0, 4) not in p._landed                                # nothing landed


def test_land_passes_a_clean_row():
    p, cells, job = _world(poison=False)
    p._copy_in = lambda todo, btodo, j: (0, None)                      # stub the device copy (CPU test)
    p.land(cells, job)                                                 # clean gs -> the gate passes
    assert p._landed.get((job, 0, 4)) == 5                             # landed into the spare slot


def test_mutant_no_peer_gate_copies_the_zero_row(monkeypatch):
    p, cells, job = _world(poison=True)
    monkeypatch.setattr(sc, "mailbox_rows_scale_gate", lambda *a, **k: None)   # MUTANT: the peer gate removed
    copied = []
    p._copy_in = lambda todo, btodo, j: (copied.extend(todo), (0, None))[1]
    p.land(cells, job)                                                 # no raise: the zero row is copied (the defect)
    assert copied and (job, 0, 4) in p._landed