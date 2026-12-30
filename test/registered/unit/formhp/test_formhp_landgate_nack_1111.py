"""formhp-landgate-1111 (K1 follow-up): a scale-word find at the peer's LAND is a NACK + drop, never a dead peer loop.

Before: the peer's LAND gate raised ScaleNonfiniteError on the swap thread, ``_finish_inflight`` re-raised it as FormhpControlError out of the
peer's round loop (the peer dies, the host disables or hangs). Now: the swap thread tags the handle (nack_reason, nack_detail = (layer, expert,
k, LAND_SCALE_NACK)), the control answers with a NACK (map unchanged), and the host's ``_scale_nack_drop`` quarantines the DOWN SLOT (seat, k),
drops the job and counts it -- no disable, no peer loop death.
"""
from __future__ import annotations

import threading
import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_control as fc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _world(poison=True):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, 8, 4)
    mb = sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, 8, 4)
    blk = nz._block(1)
    layer, expert, job, k = 0, 4, 7, 3
    mb.put_block_run(0, sc.DOWN, k, job, layer, [expert], blk, [0])
    if poison:
        row = mb.rows(0, sc.DOWN, k, 1)
        for f in ("gs13", "gs2"):
            off, nb = codec.offsets[f]
            row[0, sc._HDR_BYTES + off:sc._HDR_BYTES + off + nb] = 0                                   # the overwriter hits ONLY the payload
    L, E = 1, 8
    tm = types.SimpleNamespace(tier_of=torch.zeros((L, E), dtype=torch.int8), slot_of=torch.arange(E, dtype=torch.int32).reshape(L, E))
    p = sc.PeerSwapData(mb, types.SimpleNamespace(blocks={layer: blk}), sc.TIER_PEER1, 0, tm)
    cells = np.array([[layer, expert, sc.TIER_PEER1, 5, k]], np.int64)
    return p, cells, job


# ------------------------------------------------------------------ (1) the peer's swap thread tags the refusal
def test_the_swap_thread_tags_a_scale_find_as_a_land_nack():
    p, cells, job = _world(poison=True)
    h = p.land_async(cells, job)
    assert h.done.wait(10.0)
    p.close()
    assert h.error is None
    assert h.nack_detail == (0, 4, 3, sc.LAND_SCALE_NACK)             # (layer, expert, the DOWN slot k, tag)
    assert "ZeroGlobalsError" in h.nack or "ScaleNonfiniteError" in h.nack
    assert (job, 0, 4) not in p._landed                               # nothing landed


def test_a_clean_land_is_not_tagged():
    p, cells, job = _world(poison=False)
    p._copy_in = lambda todo, btodo, j: (0, None)
    h = p.land_async(cells, job)
    assert h.done.wait(10.0)
    p.close()
    assert h.error is None and getattr(h, "nack", None) is None


# ------------------------------------------------------------------ (2) the control answers with a NACK, not a raise
def _peer_control(h):
    pc = object.__new__(fc.PeerControl)
    pc.seat = 0
    pc._ack_lock = threading.RLock()
    pc._inflight = (11, b"fp" * 4, h)
    pc.nacks_sent, pc.acks_sent = [], []
    pc._nack = lambda seq, detail=(0, 0, 0, 0): pc.nacks_sent.append((seq, tuple(detail)))
    pc._ack = lambda *a, **k: pc.acks_sent.append((a, k))
    return pc


def test_the_control_nacks_a_tagged_land_instead_of_raising():
    p, cells, job = _world(poison=True)
    h = p.land_async(cells, job)
    assert h.done.wait(10.0)
    p.close()
    pc = _peer_control(h)
    assert pc._finish_inflight() == 1                                  # NO raise: the peer loop lives
    assert pc.nacks_sent == [(11, (0, 4, 3, sc.LAND_SCALE_NACK))] and not pc.acks_sent
    assert pc._inflight is None


def test_an_untagged_error_still_raises_by_name():
    h = sc._PrepareHandle(9)
    h.kind = "LAND"
    h.error = sc.FormhpControlError("LAND job 9: DOWN slot 3 does not carry expert")
    h.done.set()
    pc = _peer_control(h)
    with pytest.raises(sc.FormhpControlError, match="failed on this peer's swap thread"):
        pc._finish_inflight()
    assert not pc.nacks_sent


# ------------------------------------------------------------------ (3) the host drops the job and quarantines the slot
class _Ctl:
    def __init__(self, nacks):
        self.nacks = list(nacks)
        self.verified = 0

    def verify(self, block=True):
        self.verified += 1

    def take_nacks(self, job=None):
        mine = [x for x in self.nacks if job is None or int(x["job"]) == int(job)]
        self.nacks = [x for x in self.nacks if x not in mine]
        return mine


def _nack(seat=0, k=3, held=None, job=7, layer=0, expert=4):
    return {"seq": 5, "job": job, "kind": fc.KIND_LAND, "seat": seat, "peer": 1, "layer": layer, "expert": expert, "capacity": k,
            "held": sc.LAND_SCALE_NACK if held is None else held}


def _drv(nacks):
    sc._mb_slotq_reset_for_tests()
    d = object.__new__(D)
    d.control = _Ctl(nacks)
    d.skips = {}
    d._nonfinite_run = 4
    d.IDLE, d.state, d._in_commit, d._cancel = "idle", "committing", True, True
    d.job = types.SimpleNamespace(id=7)
    d.external_seats = ()
    d.seat_of_tier = {sc.TIER_PEER1: 0}
    return d


def test_the_host_quarantines_the_slot_and_drops_the_job_without_a_disable():
    d = _drv([_nack(k=3)])
    job = d.job
    assert D._nack_drop(d, job, "LAND") is True                        # also on a rig WITHOUT external seats
    assert sc._mb_slotq_active(0, 3)                                   # the DOWN slot (seat 0, k 3) leaves the k assignment
    assert d.job is None and d.state == "idle" and not d._in_commit
    assert d._nonfinite_run == 0 and d.skips["land_scale_nack"] == 1
    assert getattr(d, "disabled", None) is None
    sc._mb_slotq_reset_for_tests()


def test_a_land_without_a_nack_is_no_drop():
    d = _drv([])
    job = d.job
    assert D._nack_drop(d, job, "LAND") is False
    assert d.job is job and d.state == "committing"
    assert d.control.verified == 1                                     # the refusal is read where it is noted


def test_other_nacks_are_left_for_the_v100_logic():
    other = _nack(held=2, k=9)
    d = _drv([other, _nack(k=3)])
    assert D._scale_nack_drop(d, d.job, "LAND") is True
    assert sc._mb_slotq_active(0, 3) and not sc._mb_slotq_active(0, 9)
    assert d.control.nacks == [other]                                  # not ours: back in the list for _nack_drop
    sc._mb_slotq_reset_for_tests()


# ------------------------------------------------------------------ (4) the whole chain: peer's NACK word -> host quarantine
def test_the_nack_the_peer_sends_arrives_at_the_host_and_quarantines_the_slot():
    p, cells, job = _world(poison=True)                                # _world builds job=7, k=3, layer=0, expert=4
    h = p.land_async(cells, job)
    assert h.done.wait(10.0)
    p.close()
    pc = _peer_control(h)
    assert pc._finish_inflight() == 1                                  # the peer answers the tagged LAND with a NACK, no raise
    seq, detail = pc.nacks_sent[0]                                     # (record seq, (layer, expert, k, LAND_SCALE_NACK))
    nack = _nack(seat=0, k=detail[2], held=detail[3], job=job, layer=detail[0], expert=detail[1])
    d = _drv([nack])                                                   # the host reads the NACK the wire carried
    d.job = types.SimpleNamespace(id=job)
    assert D._nack_drop(d, d.job, "LAND") is True
    assert sc._mb_slotq_active(0, detail[2])                           # the DOWN slot (seat, k) the NACK named is quarantined
    assert d.job is None
    assert getattr(d, "disabled", None) is None
    sc._mb_slotq_reset_for_tests()
