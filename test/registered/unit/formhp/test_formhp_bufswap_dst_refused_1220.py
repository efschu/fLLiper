# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 v12: a V100 tier without a record ring is no destination of the buffer-swap executor.

Candidate ce6d617135 (v9: the V100 seats swap and get headroom): the exchange found the V100 headroom as the target of the 5090's buffer restore, and every
group onto a V100 ended at the lease -- the form store builds 1cat-nvfp4 records only, the grouped MXFP4 form of nemochonk has no ``RING_ONECAT`` -- silently,
at every boundary: ``xchg_scans=11165 xchg_launch_ms_sum=21704.7 xchg_inputs_ms_sum=3777.9`` with ``loads_host=0 loads_peer=0`` and ``SLOW-SCAN ms=460.9 ...
launched 0`` (the production boot c20bfdd17a: ``xchg_scans=226 xchg_launch_ms_sum=0.0``). Now the exchange leaves such a tier out of its cards and keeps its
cells fixed, ``_launch`` refuses it by name before anything is posted; both counted and named. The MUTANT (the check removed) is the defect again. CPU only."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOST, P1, CPU, V1 = 0, 1, 3, 4          # the 5090, a 3080, the CPU tier, a V100


class _Ring:
    def __init__(self):
        self.held = {}

    def lease(self, keys):
        return [(4096 * (k[0] * 64 + k[1]), 4096) for k in keys]

    def hold(self, l, e, holder):
        self.held[(l, e)] = holder


class _Drv:
    """A stand-in driver: tables, heat, the stages (one 3080, one V100) and the seats."""

    def __init__(self, L=2, E=12):
        self.T = np.full((L, E), CPU, np.int64)
        self.SL = np.full((L, E), -1, np.int64)
        for l in range(L):
            for i, tr in enumerate((HOST, HOST, HOST, P1, P1, P1, V1, V1)):
                self.T[l, i] = tr
                self.SL[l, i] = int(np.count_nonzero(self.T[l, :i] == tr))
        heat = np.random.default_rng(3).gamma(0.6, 10.0, size=(L, E))
        self.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=self.T, slot_of=self.SL, cpu_row=np.full((L, E), 7, np.int64)), heat=heat, L=L)
        self.seat_of_tier = {P1: 0, V1: 1}

    def lend_chain(self, drv_order=True):
        return SimpleNamespace(t3080=(P1,), v100=(V1,))


def _host(drv, rings):
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    return BX.BufSwapHost(drv, board, rings, v100_tiers=[V1], host_land=lambda l, e, r: None), board


def _group_onto_the_v100(drv):
    """The 5090's coldest expert of layer 0 down to a free V100 row (what the buffer restore launched in ce6d617135)."""
    e = int(np.flatnonzero(drv.T[0] == HOST)[0])
    return BS.Group(layer=0, moves=[BS.Move(0, e, 0, int(drv.SL[0, e]), 2, 5)], heat=1.0)


def test_a_v100_tier_without_a_record_ring_is_no_destination_named_counted_and_its_cells_fixed(monkeypatch, caplog):
    drv = _Drv()
    tiers = [HOST, P1, V1]
    cr = drv.executor.tables.cpu_row
    ex, board = _host(drv, {LN.RING_MARLIN: _Ring()})                          # no RING_ONECAT: the grouped MXFP4 boot
    s0 = dict(BX.STATS)
    with caplog.at_level(logging.WARNING, logger=BX.logger.name):
        inp = ex._xchg_inputs()
        inp2 = ex._xchg_inputs()
    assert inp is not None and V1 not in inp["tiers"] and inp["tiers"] == [HOST, P1]
    assert bool(inp["fixed"][drv.T == V1].all()) and not bool(inp["fixed"][drv.T == HOST].any())   # the V100's cells stay where they are
    assert BX.STATS["xchg_dst_refused"] - s0.get("xchg_dst_refused", 0) == 2 and inp2["tiers"] == [HOST, P1]
    said = [r.getMessage() for r in caplog.records if "DST-REFUSED" in r.getMessage()]
    assert len(said) == 1 and f"V100 tier {V1} has no record ring" in said[0], said                     # named once, counted every snapshot
    free0 = board.free_slots(1)
    f = ex._launch(_group_onto_the_v100(drv), tiers, cr)
    assert f is None and ex._launch_miss == "dst_refused" and BX.STATS["launch_dst_refused"] - s0.get("launch_dst_refused", 0) == 1
    assert board.free_slots(1) == free0 and BX.STATS["lease_miss"] == s0.get("lease_miss", 0)          # nothing posted, no lease tried
    # with the ring the V100 is a destination as before
    ex_r, _b = _host(drv, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()})
    assert ex_r.dst_refused(V1) is None and V1 in ex_r._xchg_inputs()["tiers"]
    # the MUTANT: without the check the scan plans onto the V100 again and its group ends silently at the lease (the defect of ce6d617135)
    monkeypatch.setattr(BX.BufSwapHost, "dst_refused", lambda self, t, v100=None: None)
    s1 = dict(BX.STATS)
    assert V1 in ex._xchg_inputs()["tiers"]
    f = ex._launch(_group_onto_the_v100(drv), tiers, cr)
    assert f is None and ex._launch_miss == "lease"
    assert BX.STATS["launch_dst_refused"] == s1["launch_dst_refused"] and BX.STATS["xchg_dst_refused"] == s1["xchg_dst_refused"]   # counted nowhere


def test_the_host_and_a_3080_are_never_refused():
    drv = _Drv()
    ex, _b = _host(drv, {LN.RING_MARLIN: _Ring()})
    assert ex.dst_refused(HOST) is None and ex.dst_refused(P1) is None and ex.dst_refused(V1) is not None
