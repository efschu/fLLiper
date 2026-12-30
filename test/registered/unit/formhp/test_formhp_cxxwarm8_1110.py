# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxwarm8-1110: the CXXWARM phase of batch size 8 must reach 8 rows -- the min-free-slots delayer may not hold the 8th warm request.

THE DEFECT (7xc4, Rev 19b3de9cc, boot_weg2_dkrnfnvfp4bbar1sw311100634_19b3de9cc9_1110_063450.D.log): FORMHP-CXXWARM ended with
``BOOT FAIL key=tail:bs8/track=True/interval=256/narrow by=no key of this family`` after three CATCHUPs of ~3 min. Every other tail key was armed.

THE CAUSE: with the seat runtime (formhp-seats-1109) the boot's ``max_running_requests`` is 8 (7xb4 had 6). From 8 on
``min_free_slots_delayer`` is built (``MIN_POOL_FOR_DELAY`` = 8) and for DFlash its threshold is ``min(4, max(2, (8 + 5) // 6))`` = 2:
``should_delay`` = ``running_bs > 0 and allocatable < 2``. The warm phase's rows are prefilled one at a time (64 new tokens each, the rest from the
radix cache); at ``running_bs=7, allocatable=1`` the 8th row waits in the queue until another row FINISHED (log: ``decline=gate=min_free_slots_delay(
running_bs=7,allocatable=1)``, ``Decode batch, #running-req: 7 ... #queue-req: 1``, never 8 in any greedy bs8 phase). The greedy bs8 key
``bs8/track=True/interval=256/narrow`` therefore never saw a bs8 round and never existed; the verdict (``missing_families``) names it.

THE FIX (at the cause; only the Hauptverteiler decides the seats, the seats are used): the delayer's gate skips while the seat ladder is
engaged (``formhp_seats.engaged()``) -- the seat book bounds the admission via ``get_num_allocatable_reqs``. A form without the seat ladder is unchanged.
"""

import types
import unittest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20)

GATE = "gate=min_free_slots_delay"


class _Req:
    def __init__(self, rid):
        self.rid = rid
        self.req_pool_idx = None
        self.extend_range = None
        self.retracted = False

    def reset_for_retract(self):
        self.retracted = True


class _Batch:
    def __init__(self, reqs=(), batch_is_full=False):
        self.reqs = list(reqs)
        self.batch_is_full = batch_is_full

    def is_empty(self):
        return len(self.reqs) == 0


class _PastTheDelayer(Exception):
    """The stand-in for everything BELOW the delayer's gate (the adder, the pools): reaching it = the gate did not decline."""


def _holder(waiting, allocatable, asked):
    """The holder the real ``Scheduler._get_new_batch_prefill_raw`` reads down to the min-free-slots gate (the 962b pattern)."""
    from flliper.srt.managers.min_free_slots_delayer import MinFreeSlotsDelayer
    from flliper.srt.managers.scheduler import Scheduler

    real = MinFreeSlotsDelayer(min_free_slots=2)   # the DFlash formula at max_running_requests = 8

    def should_delay(**kw):
        asked.append(dict(kw))
        return real.should_delay(**kw)

    def allocatable_reqs(running_bs):
        return allocatable

    h = types.SimpleNamespace(
        _admission_decline_note=None,
        grammar_manager=types.SimpleNamespace(has_waiting_grammars=lambda: False),
        enable_hierarchical_cache=False,
        server_args=types.SimpleNamespace(enable_flexkv=False),
        enable_priority_preemption=False,
        is_hybrid_swa=False,
        chunked_req=None,
        waiting_queue=waiting,
        _parked_decode_verdict=False,
        phase_flip_active_stack=None,
        parked_decode_set=types.SimpleNamespace(enabled=False),
        min_free_slots_delayer=types.SimpleNamespace(should_delay=should_delay),
    )
    h.enable_hicache_storage = False
    h.tree_cache = None
    h.req_to_token_pool = types.SimpleNamespace(available_size=lambda: 64)
    h._pdflip_intake_stall_observe = lambda *a, **k: None
    h._drain_prefetch_progress = lambda: {}
    h._take_uniform_head_inputs = lambda: None
    h.get_num_allocatable_reqs = allocatable_reqs
    for name in ("_get_new_batch_prefill_raw", "_rederive_latched_batch_full", "_decode_forbidden_this_phase", "_pp_scheduled_extents",
                 "_pdflip_seats_stall_off"):
        setattr(h, name, types.MethodType(getattr(Scheduler, name), h))
    return h


def _run(holder, running_batch):
    """('declined', note) when the pass returned at a gate, ('past', note) when it went on below the delayer's gate (the stubs below it raise)."""
    try:
        holder._get_new_batch_prefill_raw(None, running_batch)
    except Exception:  # noqa: BLE001 -- anything raised BELOW the gate (the holder carries no adder / pools) = the gate let the pass through
        return "past", holder._admission_decline_note
    return "declined", holder._admission_decline_note


def _warm(i, phase="greedy-bs8"):
    from flliper.srt import formhp_cxxwarm as cw

    return _Req(f"{cw.RID_PREFIX}{phase}-{i}-292830014")


class Cxxwarm8Gate(unittest.TestCase):
    def setUp(self):
        from flliper.srt import formhp_seats as fs

        self.fs = fs
        self.addCleanup(fs.install, None)
        fs.install(None)

    def _engage(self):
        self.fs.install(types.SimpleNamespace(engaged=True))

    def test_the_8th_request_at_7_running_1_free_is_admitted_with_the_seat_ladder(self):
        """7xc4: running_bs=7, allocatable=1 (the seat book grants 8) -- the pass must not end at the delayer's gate (live and warm rows alike)."""
        self._engage()
        for rows, nxt in (([_Req(f"live-{i}") for i in range(7)], _Req("live-7")),
                          ([_warm(i) for i in range(7)], _warm(7))):
            asked = []
            h = _holder([nxt], allocatable=1, asked=asked)
            verdict, note = _run(h, _Batch(reqs=rows))
            self.assertEqual(verdict, "past", f"the 8th request was held by the delayer; note={note!r}")
            self.assertNotIn(GATE, str(note))
            self.assertEqual(asked, [], "the delayer is not even asked under the seat ladder")

    def test_a_form_without_the_seat_ladder_is_unchanged(self):
        """Control: no seat runtime (or not engaged) -- the delayer declines exactly as before, for live and warm rows."""
        for rt in (None, types.SimpleNamespace(engaged=False)):
            self.fs.install(rt)
            for rows, nxt in (([_Req(f"live-{i}") for i in range(7)], _Req("live-7")),
                              ([_warm(i) for i in range(7)], _warm(7))):
                asked = []
                h = _holder([nxt], allocatable=1, asked=asked)
                verdict, note = _run(h, _Batch(reqs=rows))
                self.assertEqual(verdict, "declined", f"note={note!r}")
                self.assertIn(GATE, str(note))
                self.assertEqual(len(asked), 1)

    def test_the_seat_book_still_bounds_the_admission(self):
        """The delayer's removal does not admit past the seats: allocatable 0 is declined by the seat test below, not by the delayer's gate."""
        self._engage()
        asked = []
        h = _holder([_Req("live-7")], allocatable=0, asked=asked)
        verdict, note = _run(h, _Batch(reqs=[_Req(f"live-{i}") for i in range(8)]))
        self.assertNotIn(GATE, str(note))
        self.assertEqual(asked, [])

    def test_the_delayer_arithmetic_that_caused_it_is_the_dflash_formula_at_8(self):
        """The numbers of the cause: pool 8 builds the delayer with threshold 2 (pool 6 -- 7xb4 -- builds none)."""
        from flliper.srt.managers.min_free_slots_delayer import resolve_min_free_slots

        self.assertEqual(resolve_min_free_slots(None, 8, is_dflash_family=True), 2)
        self.assertIsNone(resolve_min_free_slots(None, 6, is_dflash_family=True))


if __name__ == "__main__":
    unittest.main()
