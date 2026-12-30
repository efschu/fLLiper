# SPDX-License-Identifier: Apache-2.0
"""formhp-ringfill-1111 (CPU, mocks): a COMMITTED job that pulls an expert off the CPU row onto a card ends that expert's lend eligibility -- for EVERY job kind,
and the home fill's two locks get a census.

The ring's HOME FILL (``_ring_fill``) runs only while no prefill room is held / due AND the KV lend ledger is empty (``_ring_lent_any``). Before this branch the
commit hook forgot ledger entries only for the room job's ``"out"`` kind, so the experts a RING FILL (kind ``None``) or a ``back`` carried onto a card kept the
ledger non-empty: every later fill was closed by a lend that had already been served. Pinned:

  * a committed job of ANY kind (ring ``None`` included) forgets exactly the pairs whose MOVE starts on the CPU tier (``m[2] == TIER_CPU``); moves from another
    source are not forgotten (their expert was never a CPU lend victim); mutant: the census/hook restricted to ``kind`` -> the ring job's victims stay, red;
  * the real ``HostKvElastic.lent_forget`` empties the ledger so ``bool(ex.lent)`` (the gate) turns False -- and only for the forgotten experts;
  * with the lend ledger open the ring plans no fill move; after the COMMIT that emptied it, the same plan emits CPU -> partner fills;
  * the gate census names WHICH lock closed the fill: ``fill_gate_room`` (held / due room), ``fill_gate_lent`` (open ledger), ``fill_runs`` (it ran);
  * a ring fill job (``room`` None) is no room job: ``room_job_state().inflight`` stays False, so the admission never waits for it.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import os
os.environ.setdefault("FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS", "0")  # formhp-fillbuf-1117: these worlds test the fill, not the V100 buffer row (test_formhp_formfill_1117)
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_ringback_1108 as RB  # noqa: E402
from test_formhp_ringback_1108 import _clean  # noqa: F401  (the shared autouse reset: RING_BACK / PINGPONG / _AUX_TL.snap)
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4, T5 = RB.T4, RB.T5
GATE_KEYS = ("fill_gate_room", "fill_gate_lent", "fill_runs")


def _reset_gate():
    sc._AUX_TL.snap = None
    for k in GATE_KEYS:
        sc.RING_PARK[k] = 0


def _fill_plan(d):
    """one ring plan with the home fill wired (``admit_fill`` on every seat); returns its moves and its notes"""
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: True, lambda seat: True, lambda seat: True)
    notes = sc._AUX_TL.ring_notes if getattr(sc._AUX_TL, "snap", None) is not None else d._ring_notes
    return mv, list(notes or [])


def test_a_committed_cpu_to_card_job_of_any_kind_forgets_its_lent_victims():
    d, room, launched = RB._world()
    calls = []
    d.lent_forget = lambda pairs: calls.append(list(pairs))
    # a RING job (kind None): the home fill's own job -- exactly the kind the old "out"-only hook never reached
    RB._commit(d, RB._job(31, [(0, 12, TIER_CPU, 0, T4, 2), (0, 8, T4, 1, TIER_HOST, 4)]))
    assert calls == [[(0, 12)]], calls                     # only the CPU-source half of the job
    # a room 'back' job: the same rule, and STILL only the CPU sources
    calls.clear()
    RB._commit(d, RB._job(32, [(0, 13, TIER_CPU, 1, T4, 3), (0, 9, T5, 0, TIER_CPU, 2)], ring=False, room="back"))
    assert calls == [[(0, 13)]], calls                      # the move INTO a CPU row is no CPU-source victim


def test_the_real_ledger_empties_so_the_gate_opens():
    _reset_gate()
    ns = types.SimpleNamespace(lent={0: {3: 5, 4: 6}})
    d, _room, _launched = RB._world()
    d.lent_forget = lambda pairs: KE.HostKvElastic.lent_forget(ns, pairs)   # the real ledger code on a bare ledger
    d.lent_any = lambda: bool(ns.lent)
    assert sc._ring_lent_any(d) is True
    RB._commit(d, RB._job(33, [(0, 3, TIER_CPU, 5, T4, 2), (0, 4, TIER_CPU, 6, T5, 0)]))
    assert ns.lent == {} and sc._ring_lent_any(d) is False     # the gate's own reading, after the commit
    # only ONE of them placed elsewhere: the other stays in the ledger (the census is exact, no blanket clear)
    ns2 = types.SimpleNamespace(lent={0: {3: 5, 4: 6}})
    d2, _r2, _l2 = RB._world()
    d2.lent_forget = lambda pairs: KE.HostKvElastic.lent_forget(ns2, pairs)
    d2.lent_any = lambda: bool(ns2.lent)
    RB._commit(d2, RB._job(34, [(0, 3, TIER_CPU, 5, T4, 2)]))
    assert ns2.lent == {0: {4: 6}} and sc._ring_lent_any(d2) is True


def _fill_world():
    """the ring's own world, every partner card at its ring seed (so the ring itself parks nothing and only the HOME FILL can move)"""
    d, room, launched = RB._world(ring_slots=1, cpu_heat=3.0)
    d.add_spare_slots(TIER_PEER1, [1, 1])
    d.add_spare_slots(TIER_PEER2, [1, 1])
    d.add_spare_slots(T5, [1, 1])
    d.room_now = lambda: room[0]                             # the room's answer comes from the world's own flag (held / due)
    return d, room, launched


def test_the_home_fill_runs_once_the_lent_victims_are_gone():
    _reset_gate()
    d, room, launched = _fill_world()
    d.lent_any = lambda: True
    mv, notes = _fill_plan(d)
    assert not [m for m in mv if int(m[2]) == TIER_CPU] and not [n for n in notes if n[0] == "fill"], (mv, notes)
    # the COMMIT of a CPU -> card job serves the ledger's victim and forgets it -- the gate is open for the next plan
    ns = types.SimpleNamespace(lent={0: {13: 1}})
    d.lent_forget = lambda pairs: KE.HostKvElastic.lent_forget(ns, pairs)
    d.lent_any = lambda: bool(ns.lent)
    RB._commit(d, RB._job(35, [(0, 13, TIER_CPU, 1, T5, 2)]))
    assert ns.lent == {}
    mv2, notes2 = _fill_plan(d)
    fills = [(m[0], m[1], m[2], m[4]) for m in mv2 if int(m[2]) == TIER_CPU]
    assert fills and all(int(m[3]) != TIER_HOST for m in fills), fills   # CPU -> a partner stage's free home
    assert [n[0] for n in notes2 if n[0] == "fill"] == ["fill"] * len(fills), notes2


def test_the_gate_census_counts_which_gate_closes_the_fill():
    _reset_gate()
    d, room, _launched = _fill_world()
    d.lent_any = lambda: False
    room[0] = True                                           # a prefill room HELD: the first lock
    _mv, notes = _fill_plan(d)
    assert sc.RING_PARK["fill_gate_room"] == 1 and sc.RING_PARK["fill_gate_lent"] == 0 and sc.RING_PARK["fill_runs"] == 0
    assert not [n for n in notes if n[0] == "fill"]
    room[0] = False
    d.lent_any = lambda: True
    _mv, notes = _fill_plan(d)
    assert sc.RING_PARK["fill_gate_room"] == 1 and sc.RING_PARK["fill_gate_lent"] == 1 and sc.RING_PARK["fill_runs"] == 0
    assert not [n for n in notes if n[0] == "fill"]
    d.lent_any = lambda: False
    _mv, notes = _fill_plan(d)
    assert sc.RING_PARK["fill_gate_room"] == 1 and sc.RING_PARK["fill_gate_lent"] == 1 and sc.RING_PARK["fill_runs"] == 1
    assert [n[0] for n in notes if n[0] == "fill"]


def test_the_fill_job_is_no_room_job_the_admission_never_waits_for_it():
    d, _room, _launched = RB._world(ring_slots=1, cpu_heat=3.0)
    job = RB._job(36, [(0, 12, TIER_CPU, 0, T4, 2)])          # a ring fill job: ``ring`` True, no room kind
    assert job.room is None and job.ring is True
    d.job, d.state = job, d.STAGING_UP                        # in flight right now
    st = sc.CascadeSwapDriver.room_job_state(d)
    assert st.inflight is False and st.kind == "pair", st     # a room job would name its kind here
