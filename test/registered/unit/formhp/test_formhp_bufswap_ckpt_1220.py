# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 v13: the buffer-swap executor MOVES experts onto a V100 member of a raw-format checkpoint -- the card lands them
from its own checkpoint (``LN.RING_CKPT``: no host bytes, no lease), its lane served by ``V100CkptLoader``.

Before: v12 kept such a V100 out of the exchange (no 1Cat record ring for the grouped MXFP4 form; candidate ce6d617135 spun ``xchg_launch_ms_sum=21704.7``
without a load), and the V100 members attached as MARLIN loaders ("FORMHP-BUFSWAP seat=2 attached (Marlin) ... (10238 MiB, pinned=1)"). The plan chain of
test_formhp_bufswap_exec_1119 on its fake driver, end to end with real lane boards. CPU only."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD"] = "0"
os.environ["FLLIPER_FORMHP_BUFSWAP_XCHG"] = "0"
os.environ["FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY"] = "0"   # its cards have no direct lanes: 5090 <-> 3080 lands from the ring (qwen-uebertrag-1223)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ckpt_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EX = _sibling("test_formhp_bufswap_exec_1119")     # _setup (the fake driver: 5090 / 3080 / V100, the plan chain's Soll), _Ring, _run
HOST, P1, V1 = EX.HOST, EX.P1, EX.V1


class _Ing:
    """The member's raw ingest: ``ingest_checkpoint`` lands an expert into a slot (here: noted)."""

    dev = torch.device("cpu")

    def __init__(self):
        self.landed = []

    def ingest_checkpoint(self, L, e, slot=None, stream=None):
        self.landed.append((int(L), int(e), int(slot)))
        return int(slot)


def _data():
    return SimpleNamespace(_shadow={}, _shadow_at={}, discard=lambda l, e: False)


def test_the_executor_moves_experts_onto_a_v100_that_lands_them_from_its_own_checkpoint():
    drv = EX._setup()
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    marlin_landed = []
    p0 = LN.SeatLoader(board, 0, {LN.RING_MARLIN: np.zeros(1 << 22, np.uint8)}, lambda l, e, r, src, rid: marlin_landed.append((l, e, r, rid)))
    ing, data = _Ing(), _data()
    p1 = BP.V100CkptLoader(ing, board, 1, data=data)
    s0 = dict(BX.STATS)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: EX._Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None, v100_ckpt=True)   # no 1Cat ring
    assert ex.dst_refused(V1) is None and ex.ring_for(V1) == LN.RING_CKPT and ex.ring_for(P1) == LN.RING_MARLIN
    boot_v100 = {(l, e) for l in range(drv.T.shape[0]) for e in range(drv.T.shape[1]) if drv.T[l, e] == V1}
    EX._run(drv, ex, {0: p0, 1: SimpleNamespace(poll=p1.at_round)})
    want = drv._central_compute({})
    tiers = [HOST, P1, V1]
    for l in range(drv.T.shape[0]):
        for e in range(drv.T.shape[1]):
            assert tiers[int(want["soll"][l, e])] == int(drv.T[l, e])            # the Soll reached, the V100 included
    on_v100 = {(l, e) for l in range(drv.T.shape[0]) for e in range(drv.T.shape[1]) if drv.T[l, e] == V1}
    landed = {(l, e) for l, e, _r in ing.landed}
    moved_in = on_v100 - boot_v100
    assert moved_in and moved_in <= landed                                      # every expert that came to the V100: landed from its own checkpoint
    assert all(rid == LN.RING_MARLIN for _l, _e, _r, rid in marlin_landed)
    assert BX.STATS["loads_ckpt"] - s0.get("loads_ckpt", 0) == len(ing.landed) and BX.STATS["lease_miss"] == s0.get("lease_miss", 0)
    assert all(data._shadow.get((l, e)) == r for l, e, r in ing.landed)        # booked: the switch flips the landed row without a copy
    assert not ex.flights and p1.ckpt_stats["landed"] == len(ing.landed)


def test_the_ckpt_lane_refuses_a_ring_load_by_name_and_a_payload_member_is_no_ckpt_member():
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ing = _Ing()
    p1 = BP.V100CkptLoader(ing, board, 1, data=_data())
    seq = board.post(1, [(0, 5, 3, LN.RING_MARLIN, 0, 4096, 1)])[0]           # a record load: this card has no ring for it
    p1.at_round()
    st, aux = board.status(1, seq)
    assert st == LN.FAIL and aux == LN.AUX_RING and not ing.landed
    seq = board.post(1, [(0, 6, 4, LN.RING_CKPT, 0, 0, 2)])[0]
    p1.at_round()
    p1.at_round()
    assert board.status(1, seq)[0] == LN.DONE and ing.landed == [(0, 6, 4)]
    assert BP._ckpt_member(SimpleNamespace(mb_mode="ckpt", ing=ing)) and not BP._ckpt_member(SimpleNamespace(mb_mode="payload", ing=ing))
    assert not BP._ckpt_member(SimpleNamespace(mb_mode="ckpt", ing=None)) and not BP._ckpt_member(None)


def test_without_ckpt_landing_the_v100_stays_refused_as_in_v12():
    drv = EX._setup()
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: EX._Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    assert ex.dst_refused(V1) is not None and "does not land from its checkpoint" in ex.dst_refused(V1)
    ex1 = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: EX._Ring(), LN.RING_ONECAT: EX._Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None, v100_ckpt=True)
    assert ex1.ring_for(V1) == LN.RING_ONECAT                                    # a 1Cat ring wins: the records come from it as before
