# SPDX-License-Identifier: Apache-2.0
"""B2 fresh-arrival fix (review 11.11.): ``d_seats._formb_need_rows`` on a FRESH request.

WHAT THIS FIXES. ``_formb_need_rows`` read only ``d_wall_head.device_need_rows``, which counts
``full_untruncated_fill_ids`` minus ``prefix_indices`` -- the array the extend path fills in
``init_next_round_input``. A freshly arrived request never ran through it: its fill ids are EMPTY,
``device_need_rows`` reads 0, and the B5 KV term (``formb_kv_room - used >= need``) then let EVERY
small newcomer through a room of 100 rows. The fix lifts the reading to the request's own footprint:
``formhp_short_first._total_len`` minus the matched prefix, never negative; the MAX of the two
readings decides, so the filled-id case keeps the device reading byte for byte (regression case 3).

Mutants (each one red here): maximum dropped, only ``device_need_rows`` -> test_fresh_request_pays_
its_total_length; the prefix not subtracted -> test_fresh_request_minus_a_matched_prefix.
"""
from __future__ import annotations

import os
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.srt.pdflip import d_seats as DS  # noqa: E402
from flliper.srt.pdflip import d_wall_head as WH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_b5_small_1111 import HEAD_REST, _world  # noqa: E402
from test_formhp_seatage_formb_1111 import RUN_ROWS, _r, _uuid, formb  # noqa: E402,F401

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _fresh(rows: int, prefix: int = 0):
    """A newcomer as the intake hands it over: origin ids present, fill ids STILL EMPTY (never
    through ``init_next_round_input``), the matched prefix as the tree left it."""
    req = _r(_uuid(200), rows, 200)
    req.full_untruncated_fill_ids = array("q")          # the stock initial state
    req.prefix_indices = list(range(prefix)) if prefix else []
    return req


# ---------------------------------------------------------------------------
# (1)+(2) the fresh reading: total minus prefix, never 0
# ---------------------------------------------------------------------------
def test_fresh_request_pays_its_total_length():
    """Empty fill ids, 8000 origin rows, no matched prefix: the OLD reading was 0 (room of 100 rows
    admitted anything); the need is the whole 8000."""
    req = _fresh(8000)
    assert WH.device_need_rows(req) == 0                # the premise of the defect
    assert DS._formb_need_rows(req) == 8000


def test_fresh_request_minus_a_matched_prefix():
    """Same fresh newcomer with a 3000-row matched prefix: only the uncached 5000 rows are need --
    the matched part is already resident and must NOT be double-counted."""
    req = _fresh(8000, prefix=3000)
    assert WH.device_need_rows(req) == 0
    assert DS._formb_need_rows(req) == 5000


# ---------------------------------------------------------------------------
# (3) regression: with FILLED fill ids the device reading still decides
# ---------------------------------------------------------------------------
def test_filled_request_keeps_the_device_reading():
    """Fill ids longer than total minus prefix (the extend path stamped them): the maximum IS the
    device reading -- the lift changes nothing for a request that already ran through the extend."""
    req = _r(_uuid(201), 8000, 201)
    req.full_untruncated_fill_ids = list(range(12000))   # wider than origin: what the device allocates
    assert WH.device_need_rows(req) == 12000
    assert DS._formb_need_rows(req) == WH.device_need_rows(req) == 12000


# ---------------------------------------------------------------------------
# (4) the B5 clause on a fresh newcomer: the KV term bites again
# ---------------------------------------------------------------------------
def test_fresh_small_newcomer_blocked_by_a_small_room(formb):
    """A fresh 8000-row newcomer beside a 100-row KV room: with need=0 the old code waved it
    through; it must wait (pdflip_d_park_first) until the room pays its rows."""
    s, head, _v, small = _world(free=100 + HEAD_REST + RUN_ROWS)
    small.full_untruncated_fill_ids = array("q")         # fresh: the stock empty fill ids
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_kv_room == 100
    assert gate.skip(small, admitted=[head.rid]) == "pdflip_d_park_first"


def test_fresh_small_newcomer_passes_with_enough_room(formb):
    """The same newcomer with a room that covers its 8000 rows: the relaxation still lets it
    through -- the fix tightens the term, it does not switch it off."""
    s, head, _v, small = _world(free=8000 + HEAD_REST + RUN_ROWS)
    small.full_untruncated_fill_ids = array("q")
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_kv_room == 8000
    assert gate.skip(small, admitted=[head.rid]) is None
