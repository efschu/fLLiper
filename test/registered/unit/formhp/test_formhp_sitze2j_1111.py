# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2j-1111 (boot boot_weg2_dkrnfnvfp4bbar1sw311111156_3ac2578315_1111_115638: 11 of 11 FORMHP-SEATCOMPACT REFUSED read
reason=open_cow_or_clear detail "…,row,8,above,6,(pp_clear)" -> 15x STRANDED, one seat pair stayed mapped): an OPEN pp zero-clear
(``req.mamba_pingpong_clear_indices``) is not a refusal reason anymore. memory_pool sets it at the ping-pong alloc (~Z.2941) and at the donate's fresh slot
(~Z.2993); ONLY ScheduleBatch.prepare_for_extend (~Z.4520) empties it -- a request that decode-only after its last extend carries it through the whole
decode, so the old survey refused it permanently. The commit now rewrites the pending ids onto the moved ones (torch.where, device idle): the copied
(still dirty) bytes sit on dst and the pending clear hits dst, never the released old id. Safety net in survey: a clear id OUTSIDE the request's track
buffer belongs to another book -> refused by name ``pp_clear_foreign`` (detail: rid + ids). The short-lived fields (``mamba_cow_src_index``,
``mamba_needs_clear``, ``mamba_slot_acquired_this_admission``: first forward only) stay refused as before, texts byte-equal; a copy_failed rollback
happens before the commit, so the clear list stands unchanged."""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_seat_compact as SC  # noqa: E402
from test_formhp_seat_compact_1110 import World, _clean  # noqa: E402,F401  (the autouse fixture comes along with it)

MIB = 1 << 20


def _w(**kw):
    return World(**kw)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (1) an open pp clear no longer blocks the compaction; the pending clear follows the moved ids, the old ids go back free
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_open_pp_clear_still_compacts_and_the_pending_clear_follows_the_moved_ids():
    w = _w()
    a = w.reqs[0]
    old_pp = a.mamba_ping_pong_track_buffer.tolist()                          # [20, 28]: both in a's track buffer
    a.mamba_pingpong_clear_indices = torch.tensor(old_pp, dtype=torch.int64)  # the request's OWN pending clear, like _alloc_ping_pong_buffer leaves it
    w.rt.note_request_end()
    w.tick(3)                                                                 # 3 live: target 1 pair; a's row 7 and ids 20 / 28 sit above / in the doomed pairs
    new_pp = a.mamba_ping_pong_track_buffer.tolist()
    assert a.req_pool_idx == 3 and new_pp != old_pp, "the compaction ran beside the open pp clear"
    clr = a.mamba_pingpong_clear_indices.tolist()
    assert clr == new_pp, "the pending clear was rewritten onto the new ids: it hits dst, never the released old id"
    assert not set(old_pp) & set(clr)
    assert set(old_pp) <= set(int(x) for x in w.alloc.free_slots.tolist()), "the old pp ids went back to the allocator"
    assert w.rt.stats.get("compact_moves", 0) >= 1 and w.rt.stats.get("compact_refused_by", {}) == {}, w.rt.stats


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (2) safety net: a clear id outside the request's track buffer refuses by name
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_clear_id_outside_the_track_buffer_refuses_pp_clear_foreign_by_name(caplog):
    w = _w()
    a = w.reqs[0]
    a.mamba_pingpong_clear_indices = torch.tensor([20, 99], dtype=torch.int64)   # 99 rides on no id of a's buffer [20, 28]
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=pp_clear_foreign" in text, text
    assert "99" in text, "the detail names the foreign id beside the rid"
    assert a.req_pool_idx == 7 and a.mamba_ping_pong_track_buffer.tolist() == [20, 28]
    assert w.rt.stats["compact_refused_by"] == {"pp_clear_foreign": 1}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (3) the short-lived fields stay refused exactly as before
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_c_an_open_cow_src_index_still_refuses_open_cow_or_clear(caplog):
    w = _w()
    a = w.reqs[0]
    a.mamba_pingpong_clear_indices = torch.tensor([20, 28], dtype=torch.int64)     # alone this would PASS now (it is in the buffer)...
    a.mamba_cow_src_index = torch.tensor([5], dtype=torch.int64)                   # ...but the open COW stays a refusal: first forward only
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        w.tick(3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=open_cow_or_clear" in text, text
    assert a.req_pool_idx == 7 and w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (4) a copy_failed rollback runs BEFORE the commit: the pending clear list stands unchanged
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d_a_copy_failed_rollback_leaves_the_pending_clear_list_as_it_was(monkeypatch):
    w = _w()
    a = w.reqs[0]
    a.mamba_pingpong_clear_indices = torch.tensor([20, 28], dtype=torch.int64)

    def bad(self, s, d):    # the byte compare fails: the copy is refused, the rollback runs
        return False

    monkeypatch.setattr(SC.Bind, "same", bad)
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"copy_failed": 1} and w.rt.stats["compact_moves"] == 0
    assert a.req_pool_idx == 7 and a.mamba_ping_pong_track_buffer.tolist() == [20, 28]
    assert a.mamba_pingpong_clear_indices.tolist() == [20, 28], "nothing was rewritten: the rollback precedes the commit's clear rewrite"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# a read anchor: the survey reads pp / buffer without ever touching the device beyond host .tolist()
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_e_the_survey_keeps_a_plain_open_pp_clear_as_a_livable_request():
    w = _w()
    a = w.reqs[0]
    a.mamba_pingpong_clear_indices = torch.tensor([28, 20], dtype=torch.int64)     # order as it came from cat(): the net compares sets of ids, not order
    live = SC.survey(w.sched, w.pool)
    assert len(live) == 3 and live[0].pp == (20, 28), "the pp clear does not drop or refuse the request"
