# SPDX-License-Identifier: Apache-2.0
# Reviewer's probes (11.11., review of ecf2744683 / 14f23155c5 / 2bb7d15ec3), kept as regression tests: each states the behaviour the commits CLAIM.
# They were red before B1 / B2 / A1 and are green with 6fe0ef1fbb, 475bff4e0c and the B1 commit.
import os
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.srt.pdflip import d_seats as DS  # noqa: E402
from test_pdflip_seat_age_hold_q698 import OLDER, _req, _run, _sched as _qsched, _victim  # noqa: E402
from test_formhp_b5_small_1111 import _world  # noqa: E402
from test_formhp_seatage_formb_1111 import formb  # noqa: E402,F401


def test_probe_idle_lift_with_the_real_queue_order():
    """ecf2744683: in a real pass admission() has run order_waiting -> the parked victim stands FIRST.
    The adder loop skips the victim (park gate) and refuses the head OLDER -> note_head_refusal(sched, OLDER, adder).
    Claimed: the idle lift reads that refusal and lifts the hold."""
    v16 = _victim("pdflip-4-16")
    older = _req(OLDER)
    sched, batch = _qsched([], DS.order_waiting([older, v16]))
    assert sched.waiting_queue[0] is v16                       # parked first: the real order
    _run(lambda: DPR.displace_for_age(sched, batch))           # arms
    DPR.note_head_refusal(sched, older, None)                  # the adder refused the HEAD
    _run(lambda: DPR.displace_for_age(sched, batch))
    assert getattr(v16, DS.DISPLACED_FOR_ATTR) is None, "idle lift did not fire: head refusal never recorded"


def test_probe_b5_fresh_small_request_pays_its_rows(formb):
    """14f23155c5: a FRESH arrival (never through init_next_round_input) has an EMPTY full_untruncated_fill_ids.
    Claimed: the KV term (kv_room - used >= device_need_rows) holds it when the room is short."""
    from test_formhp_b5_small_1111 import HEAD_REST
    from test_formhp_seatage_formb_1111 import RUN_ROWS

    # control: the same newcomer WITH fill ids is refused by a 100-row room (the commit's own semantics)
    s1, head1, _v1, small1 = _world(free=100 + HEAD_REST + RUN_ROWS)
    g1 = DPR.admission(s1, s1.running_batch)
    assert g1.formb_kv_room == 100
    assert g1.skip(small1, admitted=[head1.rid]) == "pdflip_d_park_first"
    # the fresh one: identical, only the stock initial (empty) fill ids
    s2, head2, _v2, small2 = _world(free=100 + HEAD_REST + RUN_ROWS)
    small2.full_untruncated_fill_ids = array("q")
    g2 = DPR.admission(s2, s2.running_batch)
    assert g2.formb_kv_room == 100
    assert g2.skip(small2, admitted=[head2.rid]) == "pdflip_d_park_first", "8000-row fresh newcomer passed a 100-row room"


def test_probe_preload_hold_deadline_is_per_episode():
    """2bb7d15ec3: hold_t0 is setdefault per rid and only popped for the FLIGHT's rid at landing. A head held for
    ANOTHER request's flight keeps its t0 after that flight landed; a later, new hold of the same head expires at once."""
    from flliper.srt import formhp_preload as PL

    b = {"state": {}, "n": {k: 0 for k in PL._COUNTS}}
    assert PL._hold_with_deadline(b, "head", 0.0) == PL.PENDING         # episode 1 (other flight), lands at t=5
    # ... other flight lands: _poll_flight pops hold_t0[fl['rid']] (the OTHER rid), not 'head'
    assert PL._hold_with_deadline(b, "head", 100.0) == PL.PENDING, "episode 2 expired at its first round"
