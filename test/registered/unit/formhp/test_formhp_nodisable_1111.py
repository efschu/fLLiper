"""formhp-slotq-1111 / nodisable (boot 093954 seat0:85): a clean-source DOWN-mailbox zero word (PACK_OR_COPY) is a SLOT
defect. It quarantines the mailbox SLOT (seat, DOWN, k) out of the k assignment -- NOT the source, and NEVER the whole cascade.
The SAME slot with DIFFERENT sources is the overwriter signature: a loud DEFECT line + the same_slot_diff_src counter.

Acceptance: same slot -> slot quarantine + DEFECT, no disable; different slots -> no disable. _assign_k skips the quarantined slot.
Mutant: the slot quarantine disabled -> the same slot is reassigned (the defect returns).
"""
from __future__ import annotations

import types

import numpy as np

from flliper.srt import formhp_quarantine as fq
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _drv(L=64, E=315):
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
    d._nonfinite_run = 0
    tt = types.SimpleNamespace(tier_of=np.zeros((L, E), np.int8), slot_of=np.zeros((L, E), np.int8),
                               cpu_row=np.zeros((L, E), np.int8))
    d.executor = types.SimpleNamespace(tables=tt)
    return d


def _exc(pairs, seat=0, k=85):
    e = sc.ZeroGlobalsError(f"DOWN mailbox job 3 seat{seat}:{k}: 2 mailbox row word(s) non-finite / zero -- not landed")
    e.bad_pairs = tuple(pairs)
    e.gate_what = f"DOWN mailbox job 3 seat{seat}:{k}"
    return e


def _drop(d, pairs, job_id=3, seat=0, k=85):
    job = types.SimpleNamespace(id=job_id, moves=[], down=[])
    return D._nonfinite_drop(d, job, _exc(pairs, seat, k), diagnose=False)


def test_same_slot_different_sources_quarantines_slot_and_defects_no_disable():
    d = _drv()
    for i in range(9):                                   # nine DIFFERENT clean sources, ALL in slot seat0:85 (boot 093954)
        assert _drop(d, ((i, i + 1),), job_id=100 + i, seat=0, k=85) is True
    assert d.disabled is None                            # the swap is NOT disabled
    assert d._nonfinite_run == 0
    assert sc._mb_slotq_active(0, 85)                    # the SLOT is quarantined
    assert sc._MB_SLOTQ_STATS["same_slot_diff_src"] == 8  # 9 sources in one slot -> 8 "different source" DEFECTs
    assert d.skips["mb_slotq_booked"] == 9


def test_different_slots_no_disable_and_no_false_defect():
    d = _drv()
    for i in range(9):                                   # nine different sources in nine DIFFERENT slots
        assert _drop(d, ((i, i + 1),), job_id=200 + i, seat=0, k=i) is True
    assert d.disabled is None
    assert d._nonfinite_run == 0
    assert sc._MB_SLOTQ_STATS["same_slot_diff_src"] == 0  # each slot saw only one source: no overwriter DEFECT
    assert all(sc._mb_slotq_active(0, i) for i in range(9))


def test_assign_k_skips_the_quarantined_slot():
    sc._mb_slotq_reset_for_tests()
    sc._mb_slotq_book(0, 2, (7, 70))                     # quarantine DOWN slot 2 of seat 0
    job = types.SimpleNamespace(down=[(0, -1, 7, e, 3, e) for e in range(5)], up=[], bdown=[], bup=[])
    sc._assign_k(job)
    ks = [it[1] for it in job.down]
    assert 2 not in ks                                   # the quarantined slot is skipped
    assert ks == [0, 1, 3, 4, 5]                         # five items, slot 2 left out
    sc._mb_slotq_reset_for_tests()


def test_mutant_no_slot_quarantine_reassigns_the_same_slot(monkeypatch):
    """MUTANT: the slot quarantine is a no-op -> _assign_k reassigns the bad slot (the defect the fix removes)."""
    sc._mb_slotq_reset_for_tests()
    monkeypatch.setattr(sc, "_mb_slotq_active", lambda seat, k: False)   # MUTANT: quarantine never active
    sc._mb_slotq_book(0, 2, (7, 70))
    job = types.SimpleNamespace(down=[(0, -1, 7, e, 3, e) for e in range(5)], up=[], bdown=[], bup=[])
    sc._assign_k(job)
    ks = [it[1] for it in job.down]
    assert 2 in ks                                       # the bad slot is reassigned (the defect)
    assert ks == [0, 1, 2, 3, 4]
    sc._mb_slotq_reset_for_tests()


def test_source_not_blocked_long_term_by_a_slot_defect():
    d = _drv()
    assert _drop(d, ((5, 50),), job_id=3, seat=0, k=85) is True
    # the slot is quarantined; the source may be briefly in srcq but the SLOT is the durable block
    assert sc._mb_slotq_active(0, 85)
    assert d.disabled is None