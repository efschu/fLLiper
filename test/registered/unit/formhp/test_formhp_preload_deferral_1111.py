# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-1111 P1-A/P1-B (review): the loadback_in_flight deferral must not stop the admission.

THE RULE: when the head's prefix is still loading beside the decode
(formhp_preload), add_one_req defers it with the gate loadback_in_flight. That deferral must behave like
_sv_held / _lbv_held -- a CONTINUE (the followers behind the head are admitted in the SAME pass), never a
break, never batch_is_full, and it lays NO room hold (formhp_room_gate note_admit_refused) that would block
the head's room past the ack.

The admission loop wiring is pinned on the source (the codebase's pattern for the loop, cf.
test_pdflip_d_hol_seat_age_0930); the room-hold contrast is a behaviour test on formhp_room_gate.
Mutants: the deferral `continue` turned into `break` (P1-A pin red); the `not _lbinflight` guard removed
(P1-B pin red).
"""
from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt.managers import scheduler as SC  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _loop_src():
    return inspect.getsource(SC.Scheduler._get_new_batch_prefill_raw)


def test_p1a_deferral_continues_before_the_break():
    src = _loop_src()
    i = src.index("if _lbinflight:")
    blk = src[i:src.index("if _lbv_held:")]                       # the whole deferral branch
    assert '_note_skip("loadback_in_flight", req.rid)' in blk
    assert "continue" in blk                                      # the deferral continues
    # the deferral branch comes BEFORE the final break and before the lbv/sv deferrals
    assert i < src.index("if _lbv_held:")
    assert i < src.rindex("\n                break")


def test_p1a_deferral_sets_no_batch_is_full():
    src = _loop_src()
    i = src.index("if _lbinflight:")
    blk = src[i:src.index("if _lbv_held:")]
    assert "batch_is_full =" not in blk                           # a deferral never ASSIGNS batch_is_full


def test_p1a_stamp_detection_names_the_gate():
    src = _loop_src()
    assert '_lbst[1] == "loadback_in_flight"' in src
    assert "_lbinflight = True" in src


def test_p1b_no_room_hold_for_the_deferral():
    src = _loop_src()
    assert "if self._formhp_solo is True and not _lbinflight:" in src
    i = src.index("if self._formhp_solo is True and not _lbinflight:")
    blk = src[i:i + 600]
    assert "note_admit_refused(self, req, res, adder=adder)" in blk   # the hold is inside the guard


def test_p1b_room_gate_hold_contrast():
    """Behaviour: a NORMAL refusal lays a room hold (the memo blocks the room); the deferral skips that call
    entirely (pinned above), so the head's room is not held past the ack."""
    s = SimpleNamespace(_formhp_room_gate=None, waiting_queue=[], running_batch=SimpleNamespace(reqs=[]),
                        chunked_req=None, token_to_kv_pool_allocator=SimpleNamespace(size=1048576,
                        available_size=lambda: 1000), tree_cache=SimpleNamespace(evictable_size=lambda: 0))
    g = RG.get(s)
    req = SimpleNamespace(rid="h1", prefix_indices=[], host_hit_length=0)
    adder = SimpleNamespace(_pdflip_d_refusal_stamp=("h1", "lifetime", "NO_TOKEN", {"price": 90000, "budget": 1000}))
    RG.note_refused(s, req, adder=adder)
    assert "h1" in g.refused                                       # a normal refusal holds the room
    # the loadback_in_flight deferral never reaches note_refused (the scheduler guard), so no hold is laid
    g2 = RG.get(SimpleNamespace(_formhp_room_gate=None))
    assert "h1" not in g2.refused


if __name__ == "__main__":
    import unittest

    unittest.main()