"""formhp-slotq-1111 B2 (staging level): _build_items lowers the seat cap by the active quarantined DOWN slots (_assign_k skips them); an over-full
job is BuildRefusedError, never an out-of-range k -> _disable. Mutant: no cap reduction -> the job is not refused. (B1: test_formhp_slotq_b1_1111.)
"""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
TH, TP = sc.TIER_HOST, sc.TIER_PEER1


def _mb(slots=4):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, 4)
    return sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, 4)


def _drv(mb):
    d = object.__new__(D)
    L, E = 1, 8
    tt = types.SimpleNamespace(tier_of=torch.full((L, E), TH, dtype=torch.int8),
                               slot_of=torch.arange(E, dtype=torch.int32).reshape(L, E),
                               cpu_row=torch.full((L, E), -1, dtype=torch.int32))
    d.executor = types.SimpleNamespace(tables=tt)
    d.mailbox = mb
    d.seat_of_tier = {TP: 0}
    d.external_seats = ()
    d.holder = {}
    d.lent_code_override = 99
    d.skips = {}
    return d


def _ring_job(n):
    job = sc._Job(id=1, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.bar_on = True, True, False
    job.moves = [(0, e, TH, e, TP, e) for e in range(n)]   # host -> peer1, n down items
    job.zero_copy = set()
    return job


def test_b2_overfull_job_with_a_quarantined_slot_is_build_refused():
    sc._mb_slotq_reset_for_tests()
    mb = _mb(slots=4)
    d = _drv(mb)
    sc._mb_slotq_book(0, 0, (0, 0))                       # one DOWN slot of seat 0 quarantined
    job = _ring_job(4)                                     # n = slots = 4 items
    with pytest.raises(sc.BuildRefusedError, match="exceed the lane's 3 slots"):
        D._build_items(d, job)                             # cap = 4 - 1 = 3, n = 4 -> refused, NOT _disable
    sc._mb_slotq_reset_for_tests()


def test_b2_fits_when_one_slot_quarantined_and_n_reduced():
    sc._mb_slotq_reset_for_tests()
    mb = _mb(slots=4)
    d = _drv(mb)
    sc._mb_slotq_book(0, 0, (0, 0))
    job = _ring_job(3)                                     # n = 3 = cap -> fits
    D._build_items(d, job)
    sc._assign_k(job)
    ks = sorted(it[1] for it in job.down)
    assert 0 not in ks                                     # the quarantined slot is skipped by _assign_k
    assert ks == [1, 2, 3]
    sc._mb_slotq_reset_for_tests()
