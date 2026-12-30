# SPDX-License-Identifier: Apache-2.0
"""B5 round 2 (review 1111): the Form B relaxation for SMALL newcomers, tightened.

WHAT THIS FIXES (the 7828c6c2e4 round). ``AdmissionGate.skip`` let EVERY newcomer through as soon as
``formb_free_seats - newcomers > 0`` -- one seat count, nothing about the request, the head or the KV.
That is too loose beside a waiting head: a big head sat on ``loadback_no_room`` while every tiny
arrival walked past it into a seat, and the victims that had been parked FOR that head came back to a
pool that was already fuller than the head needed.

THE RULE (small ones are preferred, but never at the cost of the head or of the victims'
return). The relaxation needs ALL of it at once:

1. SMALL: ``formhp_short_first.uncached(req) <= rows_frac() * server_args.chunked_prefill_size``. No
   readable chunk width -> no size bound -> no relaxation (the barrier stands, never "all is small").
2. KV room for what is LEFT: ``pool (available + payable evictable) - device_need_rows(chunked head) -
   the parked victims' own footprint``, minus what THIS pass already let through.
3. Never while the head waits: a DISPLACED_FOR head that still stands in the waiting queue (not
   admitted, not chunk-prefilling) holds the relaxation; a head that is already being prefilled does not.
4. The seat cap is the GRANTED (mapped) seats (``formhp_seats.granted_seats()``), not
   ``max_running_requests`` -- only mapped seats host a newcomer. The stock number stays the fallback
   for the case the seat runtime is not engaged (then every configured seat is mapped anyway).

The flip forms stay as they are: ``d_seats._formb_barrier_on`` is False there and the gate clears the
three inputs, so their barrier is byte for byte the old one.

Mutants (each one red here): the small bound dropped -> test_big_request_is_not_preferred; head_waits
ignored -> test_head_still_waiting_holds_the_relaxation; the KV term dropped ->
test_kv_room_too_short_from_the_heads_rest / test_kv_room_too_short_from_the_return_reserve; the cap
back on max_running_requests -> test_cap_comes_from_granted_seats.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.srt.pdflip import d_seats as DS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_seatage_formb_1111 import (HEAD_ROWS, RUN_ROWS, _r,  # noqa: E402
                                            _sched, _uuid, formb)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHUNK = 20000                 # server_args.chunked_prefill_size
SMALL_ROWS = CHUNK // 2       # rows_frac() default 0.5
HEAD_PREFIX = 486000          # a head that already has most of its span resident
HEAD_REST = HEAD_ROWS - HEAD_PREFIX
POOL_FREE = 800000            # this pass's pool reading (available + payable evictable)


def _world(free=POOL_FREE, *, vrows=RUN_ROWS, chunked=True, chunk=CHUNK, prefix=HEAD_PREFIX):
    """Form B: a head that got its first chunk, one victim parked for it, one seat running, a pool reading."""
    head = _r(_uuid(100), HEAD_ROWS, 100)
    head.prefix_indices = [0] * prefix                        # the rest the head still allocates
    victim = _r(_uuid(101), vrows, 101)
    DS.mark_parked(victim, DS.SITE_PRESSURE, now=0.0)
    setattr(victim, DS.DISPLACED_FOR_ATTR, head.rid)
    running = [_r(_uuid(1), RUN_ROWS, 1)]
    small = _r(_uuid(105), 8000, 105)
    s = _sched(running, [head, victim, small], free)
    s.server_args.chunked_prefill_size = chunk
    if chunked:
        s.chunked_req = head                                  # the head left waiting: first chunk done
    return s, head, victim, small


# ---------------------------------------------------------------------------
# (a) the positive case: small, a free GRANTED seat, the head mid-prefill, KV pays -> no park_first
# ---------------------------------------------------------------------------
def test_small_newcomer_passes_when_every_term_holds(formb):
    s, head, victim, small = _world()
    gate = DPR.admission(s, s.running_batch)
    assert gate is not None
    assert gate.formb_small_rows == SMALL_ROWS
    assert gate.formb_kv_room == POOL_FREE - HEAD_REST - RUN_ROWS     # pool - head's rest - victim's return
    assert gate.formb_head_waits is False                             # the head is being prefilled already
    assert gate.skip(head, admitted=[]) is None                       # the head goes first, as always
    assert gate.skip(small, admitted=[head.rid]) is None              # the small one beside it, FREE seat
    assert gate.skip(victim) == "pdflip_d_park_older_live"            # the victim keeps its own held seat


def test_each_newcomer_pays_its_rows_from_the_room(formb):
    """The room is spent by what THIS pass already let through: the THIRD small one is the one that does
    not fit, so it waits -- the relaxation is not an unlimited yes."""
    need = 8000
    small1, small2, small3 = (_r(_uuid(n), need, n) for n in (105, 106, 107))
    s, head, victim, _small = _world(free=20000 + HEAD_REST + RUN_ROWS)
    s.waiting_queue = [head, victim, small1, small2, small3]
    gate = DPR.admission(s, s.running_batch)
    room = gate.formb_kv_room                                     # pool - head's rest - reserve = 20000
    assert room == 20000
    assert gate.skip(small1, admitted=[head.rid]) is None
    assert gate.skip(small2, admitted=[head.rid, small1.rid]) is None
    assert room - 2 * need < need <= room - need                  # the third is the one without room
    assert gate.skip(small3, admitted=[head.rid, small1.rid, small2.rid]) == "pdflip_d_park_first"


# ---------------------------------------------------------------------------
# (b) every term alone refuses: big, a waiting head, the head's rest, the victims' return
# ---------------------------------------------------------------------------
def test_big_request_is_not_preferred(formb):
    """uncached 20000 above the bound 10000: a big arrival is NOT one of the preferred small ones."""
    big = _r(_uuid(107), CHUNK, 107)
    s, head, _victim, _small = _world()
    s.waiting_queue = list(s.waiting_queue) + [big]
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_small_rows == SMALL_ROWS and gate.formb_head_waits is False
    assert gate.skip(big, admitted=[head.rid]) == "pdflip_d_park_first"


def test_head_still_waiting_holds_the_relaxation(formb):
    """The head has NOT been admitted yet (no chunked_req): it waits for nothing but its own seat, so the
    small one waits behind it. Mid-prefill, with the very same numbers, the small one goes."""
    s, head, _victim, small = _world(chunked=False)
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_head_waits is True                          # the head still stands in waiting
    assert gate.formb_kv_room >= 8000                             # the KV would pay -- only the head refuses
    assert gate.skip(small, admitted=[]) == "pdflip_d_park_first"
    s.chunked_req = head                                          # now the head is being prefilled
    assert DPR.admission(s, s.running_batch).skip(small, admitted=[]) is None


def test_kv_room_too_short_from_the_heads_rest(formb):
    """The chunk-prefilling head still allocates its REST. Same pool, same victim: a head that is mostly
    resident leaves room for the newcomer, a head with nothing resident does not."""
    free = HEAD_ROWS + RUN_ROWS + 5000
    tight, _h, _v, small = _world(free=free, prefix=0)            # nothing matched: rest = the whole head
    gate = DPR.admission(tight, tight.running_batch)
    assert gate.formb_kv_room == 5000                             # pool - head's rest - victim's return
    assert gate.skip(small, admitted=[]) == "pdflip_d_park_first"
    loose, _h2, _v2, small2 = _world(free=free, prefix=HEAD_ROWS - 4000)     # only 4000 rows to go
    late = DPR.admission(loose, loose.running_batch)
    assert late.formb_kv_room == free - 4000 - RUN_ROWS
    assert late.skip(small2, admitted=[]) is None


def test_kv_room_too_short_from_the_return_reserve(formb):
    """The parked victim must get its OWN footprint back -- that is what the room is measured against,
    and a bigger victim takes the room away out of the very same pool."""
    ok, head, _v, small = _world(free=200000, vrows=100)          # a small victim: room left
    gate = DPR.admission(ok, ok.running_batch)
    assert gate.formb_kv_room == 200000 - HEAD_REST - 100
    assert gate.skip(small, admitted=[head.rid]) is None
    deep, _h, _v2, small2 = _world(free=200000, vrows=195000)     # the victim needs its span back
    late = DPR.admission(deep, deep.running_batch)
    assert late.formb_kv_room == 200000 - HEAD_REST - 195000
    assert late.skip(small2, admitted=[]) == "pdflip_d_park_first"


def test_no_chunk_width_means_no_relaxation(formb):
    """An unreadable chunk width leaves the size bound unknown -> nothing counts as small -> the barrier
    stands. It never widens to "everything is small"."""
    s, _head, _victim, small = _world(chunk=0)
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_small_rows is None
    assert gate.skip(small, admitted=[]) == "pdflip_d_park_first"


# ---------------------------------------------------------------------------
# (c) the cap is the GRANTED seats, not max_running_requests
# ---------------------------------------------------------------------------
def test_granted_seats_reads_the_runtime(formb):
    assert FS.granted_seats() is None                             # no runtime engaged: no cap from here
    prev = FS.runtime()
    FS.install(SimpleNamespace(engaged=True, granted=3))
    try:
        assert FS.granted_seats() == 3
    finally:
        FS.install(prev)
    assert FS.granted_seats() is None


def test_cap_comes_from_granted_seats(formb, monkeypatch):
    """4 granted seats at max_running_requests=8: the gate counts on the GRANTED number (4 - running -
    parked = 2 free seats), so the SECOND small one is refused although the configured seat count would
    still offer 6."""
    monkeypatch.setattr(FS, "granted_seats", lambda: 4)
    small1, small2 = _r(_uuid(105), 8000, 105), _r(_uuid(106), 9000, 106)
    s, head, victim, _small = _world()
    s.waiting_queue = [head, victim, small1, small2]
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_free_seats == 4 - 1 - 1                     # granted - running - parked = 2
    assert gate.skip(small1, admitted=[head.rid]) is None         # one seat left beside the head
    assert gate.skip(small2, admitted=[head.rid, small1.rid]) == "pdflip_d_park_first"


def test_cap_falls_back_only_without_the_seat_runtime(formb):
    """No engaged seat runtime (every configured seat is mapped anyway): the stock number is the cap."""
    small = _r(_uuid(105), 8000, 105)
    s, head, victim, _small = _world()
    s.waiting_queue = [head, victim, small]
    gate = DPR.admission(s, s.running_batch)
    assert gate.formb_free_seats == 8 - 1 - 1                     # max_running_requests, the fallback
    assert gate.skip(small, admitted=[head.rid]) is None
