"""formhp-slotq-1111 B3: a CLEAN source (DOWN-GATE-DIAG PACK_OR_COPY) is NOT booked in the source book _SRCQ -- the SLOT is quarantined, a hot
expert must not be blocked 600 s from moving up. A source that is bad ITSELF (SOURCE_BAD) is the defect and IS booked as before; so is every pair
when the gate's slot cannot be read from its name. Mutants: the booking in front of the slot branch (B3 undone) -> the clean pair is in _SRCQ;
no source check -> the bad source stays unbooked.
"""
from __future__ import annotations

import types

import numpy as np
import torch

from flliper.srt import formhp_quarantine as fq
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
L, E = 16, 64


def _drv(cpu_sg=1.0):
    sc._srcq_reset_for_tests()
    sc._mb_slotq_reset_for_tests()
    fq.QUARANTINE.clear()
    d = object.__new__(D)
    d.next_job = 10
    d.disabled = None
    d.state = getattr(D, "IDLE", "idle")
    d.job = None
    d.skips = {}
    d._in_commit = False
    d._cancel = False
    tt = types.SimpleNamespace(tier_of=np.full((L, E), sc.TIER_CPU, np.int8), slot_of=np.full((L, E), 2, np.int8),
                               cpu_row=np.full((L, E), 2, np.int8))
    d.executor = types.SimpleNamespace(tables=tt)
    row = types.SimpleNamespace(sg=cpu_sg, su=1.0, sd=1.0)
    d.store = types.SimpleNamespace(cpu={5: {7: row}}, host=types.SimpleNamespace(blocks={}))
    return d


def _job():
    # a DOWN item = (seat, k, layer, expert, src tier, src addr): (5, 50) from the store row 7
    return types.SimpleNamespace(id=3, moves=[], down=[(0, 85, 5, 50, sc.TIER_CPU, 7)])


def _exc(what="DOWN mailbox job 3 seat0:85"):
    e = sc.ZeroGlobalsError("DOWN mailbox job 3 seat0:85: 2 mailbox row word(s) non-finite / zero -- not landed: layer=5 expert=50 gs13; layer=5 expert=50 gs2")
    e.bad_pairs = ((5, 50),)
    e.gate_what = what
    return e


def test_a_clean_source_is_not_booked_the_slot_is():
    d = _drv(cpu_sg=1.0)                                       # the store row is finite: PACK_OR_COPY
    assert D._nonfinite_drop(d, _job(), _exc(), diagnose=False) is True
    assert (5, 50) not in sc._SRCQ                             # B3: the hot expert stays free to move up
    assert sc._mb_slotq_active(0, 85)                          # the slot is the defect
    assert d._nonfinite_run == 0 and d.disabled is None


def test_a_bad_source_is_booked_and_its_slot_is_not_blamed():
    d = _drv(cpu_sg=0.0)                                       # the store row reads scale 0: SOURCE_BAD
    assert D._nonfinite_drop(d, _job(), _exc(), diagnose=False) is True
    assert (5, 50) in sc._SRCQ                                 # the source IS the defect: no planner may choose it again
    assert not sc._mb_slotq_active(0, 85)                      # the slot is innocent
    assert d._nonfinite_run == 0 and d.disabled is None


def test_an_unreadable_slot_name_books_the_source():
    d = _drv(cpu_sg=1.0)
    assert D._nonfinite_drop(d, _job(), _exc(what="DOWN mailbox job 3"), diagnose=False) is True
    assert (5, 50) in sc._SRCQ                                 # no slot to blame -> the old source booking, never a silent loop
    assert not sc._MB_SLOTQ
    assert d.disabled is None


def test_down_src_bad_reads_the_5090_arena_slot():
    d = _drv()
    gs13 = torch.tensor([1.0, 0.0, 2.0])
    d.store.host.blocks = {5: types.SimpleNamespace(gs13=gs13, gs2=torch.ones(3))}
    job = types.SimpleNamespace(id=1, down=[(0, 0, 5, 50, sc.TIER_HOST, 1), (0, 1, 5, 51, sc.TIER_HOST, 0)])
    assert D._down_src_bad(d, job, 5, 50) is True              # gs13[1] == 0
    assert D._down_src_bad(d, job, 5, 51) is False             # gs13[0] == 1, gs2 == 1
    assert D._down_src_bad(d, job, 5, 99) is None              # not a DOWN item
    sc._mb_slotq_reset_for_tests()
