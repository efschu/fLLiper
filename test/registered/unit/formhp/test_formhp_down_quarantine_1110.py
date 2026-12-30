# SPDX-License-Identifier: Apache-2.0
"""formhp-downgate-1110 (desk findings, boot image 5 and boot 034501; review BLOCK 10.11.): the DOWN mailbox path books its SOURCE and keeps
it out of EVERY planner. Boot 034501: (layer 7, expert 126) was dropped through 9 jobs -- every drop counted into FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX until
the swap switched itself off. Pinned here (CPU only): the gate returns ALL bad pairs (``exc.bad_pairs``, ``exc.gate_what``); a DOWN mailbox drop books them in
the MODULE book ``_SRCQ`` (one deadline per pair, set at the first booking, never renewed); ``_with_quarantine`` -- the door of the pair planner, room, way
back, peer room and lend cascade -- and the ring (``_ring_moves`` / ``_ring_fill``) read it, also when the shared ``formhp_quarantine`` is emptied from outside
(ROOM-RAM-COPY); a job in flight when the pair was booked ends WITHOUT counting, a job planned AFTER the booking that still carries the pair is a named
LEAK and counts toward the limit (so a planner that goes past the book still switches the swap off); different bad sources count one by one; the commit
entry (``_flip_cpu_scales``) and UP-gate errors are never booked and count as before; the DOWN-GATE-DIAG line speaks once per freshly booked pair and
reads a CPU source row from the DOWN entry's own address.
"""

from __future__ import annotations

import logging
import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from flliper.srt import formhp_quarantine as fq
from flliper.srt.layers.moe import formhp_swap_cascade as sc


D = sc.CascadeSwapDriver
MAILBOX_MSG = ("DOWN mailbox job 3 seat0:5: 2 mailbox row word(s) non-finite / zero -- not landed: "
               "layer=15 expert=314 gs13; layer=15 expert=314 gs2")


def _drv(tier=0, slot=2, L=16, E=315):
    """Lean driver (the peerclass/early_land style): tables mirror + skips, no device. The source book is module-global."""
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
    tt = types.SimpleNamespace(tier_of=np.full((L, E), tier, np.int8), slot_of=np.full((L, E), slot, np.int8),
                               cpu_row=np.full((L, E), slot, np.int8))
    d.executor = types.SimpleNamespace(tables=tt)
    return d


def _exc(msg=MAILBOX_MSG, pairs=((15, 314),), what="DOWN mailbox job 3 seat0:5", exc_cls=None):
    e = (exc_cls or sc.ZeroGlobalsError)(msg)
    e.bad_pairs = tuple(pairs)
    e.gate_what = what
    return e


def _job(msg_id=3, down=None):
    return types.SimpleNamespace(id=msg_id, moves=[], down=list(down or []))


def _drop(d, job_id=3, **kw):
    return D._nonfinite_drop(d, _job(msg_id=job_id), _exc(**kw), diagnose=False)


# --------------------------------------------------------------------------------- (A) the source book
def test_jobs_in_flight_at_the_booking_end_without_counting_and_the_book_stands():
    d = _drv()
    assert _drop(d, job_id=3) is True                               # first drop: the SLOT is quarantined, NOT counted (nodisable)
    assert d._nonfinite_run == 0 and d.skips["nonfinite_drop_srcq"] == 1
    for jid in range(4, 10):                                        # jobs 4..9 in flight: same slot, same source
        fq.QUARANTINE.clear()                                       # ROOM-RAM-COPY lifts the shared set again and again
        assert _drop(d, job_id=jid) is True
    # formhp-slotq-1111 (B3): the source is NOT booked (a hot expert stays free); the slot stays quarantined; no disable
    assert d._nonfinite_run == 0 and d.skips["nonfinite_drop_srcq"] == 7 and d.disabled is None
    assert sc._mb_slotq_active(0, 5)                                # the slot quarantine stands regardless of the shared set
    assert 314 not in sc._srcq_pins(15)                             # B3: clean source not booked


def test_a_job_planned_after_the_booking_that_carries_the_pair_is_a_leak_and_counts(caplog):
    d = _drv()
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    # formhp-slotq-1111 (B3): a fresh DOWN drop quarantines the slot, not the source; the leak path needs a pre-booked source
    sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2)         # since_job = next_job = 10
    results = [_drop(d, job_id=10 + i) for i in range(9)]           # ids >= since_job (10): a planner went past the book (leaks)
    assert results[:8] == [True] * 8 and results[8] is False        # leaks still count: the 9th leak trips run 9 > 8
    assert d.skips["srcq_leak"] == 9 and d._nonfinite_run == 9
    assert any("SRCQ LEAK" in r.getMessage() for r in caplog.records)


def test_a_repeat_does_not_renew_the_slot_deadline(monkeypatch):
    # formhp-slotq-1111 (B3): the durable block is the SLOT quarantine; a repeat source in the same slot does not renew its deadline
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MB_SLOTQ_TTL_S", "0.6")
    import time
    sc._mb_slotq_reset_for_tests()
    sc._mb_slotq_book(0, 5, (15, 314))
    time.sleep(0.4)
    sc._mb_slotq_book(0, 5, (15, 314))                              # a repeat inside the TTL: would have renewed the deadline
    assert sc._mb_slotq_active(0, 5)
    time.sleep(0.4)                                                 # 0.8 s after the FIRST booking: past its deadline
    assert not sc._mb_slotq_active(0, 5)
    sc._mb_slotq_reset_for_tests()


def test_different_bad_sources_are_booked_not_counted_and_the_swap_stays_on():
    # formhp-nodisable-1111: a DOWN-mailbox zero word blocks ONLY its source (srcq), never the whole
    # cascade. Nine DIFFERENT fresh sources in a row (boot 093954 job 590) used to trip NONFINITE_DROP_MAX and disable the swap
    # for the rest of the boot -- now each is booked and the swap goes on.
    d = _drv()
    for i in range(9):
        assert _drop(d, what=f"DOWN mailbox job 3 seat0:{i}", pairs=((i, i + 1),)) is True   # nine DIFFERENT slots, none counted
    assert d._nonfinite_run == 0 and d.skips.get("nonfinite_drop", 0) == 0
    assert d.skips["nonfinite_drop_srcq"] == 9
    assert d.disabled is None                                       # the swap is NOT disabled
    # formhp-slotq-1111 (B3): each DIFFERENT slot is quarantined; the sources are NOT booked (a hot expert stays free to move up)
    assert all(sc._mb_slotq_active(0, i) for i in range(9))
    assert not any((i, i + 1) in sc._SRCQ for i in range(9))
    assert sc._MB_SLOTQ_STATS["same_slot_diff_src"] == 0            # different slots: no overwriter signature


def test_non_srcq_nonfinite_still_counts_toward_the_disable_limit():
    # the disable mechanism stays for errors the source book does NOT name (e.g. a converted-gate error, not a DOWN mailbox drop)
    d = _drv()
    for i in range(8):
        assert _drop(d, what=f"DOWN job {i} converted", pairs=((i, i + 1),)) is True
    assert d._nonfinite_run == 8 and d.skips["nonfinite_drop"] == 8
    assert _drop(d, what="DOWN job 8 converted", pairs=((8, 9),)) is False   # the ninth disables (unchanged for non-srcq errors)
    assert d._nonfinite_run == 9


def test_all_bad_pairs_of_the_gate_reach_the_slot_quarantine_not_only_the_four_the_text_names():
    d = _drv()
    pairs = tuple((15, 300 + i) for i in range(6))
    assert _drop(d, pairs=pairs) is True                            # all six pairs, one DOWN slot (seat0:5)
    # formhp-slotq-1111 (B3): the slot is quarantined and every pair is tracked as a source of that slot (not just the four named)
    assert sc._mb_slotq_active(0, 5)
    assert sc._MB_SLOTQ[(0, 5)][1] == {(15, 300 + i) for i in range(6)}


def test_commit_entry_and_up_gate_errors_are_never_booked_and_count_as_before():
    d = _drv()
    m = "job 3: 1 of 1 spare CPU row(s) carry non-finite global scales -- not committed, not live: layer=15 expert=314 row=2"
    for i in range(3):
        assert D._nonfinite_drop(d, _job(msg_id=20 + i), sc.ScaleNonfiniteError(m), diagnose=False) is True
    assert d._nonfinite_run == 3 and not sc._SRCQ                   # the slotquar leak rule stays reachable at the commit entry
    e = _drv()
    assert _drop(e, what="UP mailbox job 3 seat0:5") is True and not sc._SRCQ     # an UP gate error books nothing


def test_the_slot_quarantine_lifts_by_the_deadline_only(monkeypatch):
    # formhp-slotq-1111 (B3): the slot quarantine lifts by its TTL; a fresh drop re-quarantines, no disable
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MB_SLOTQ_TTL_S", "0")
    d = _drv()
    assert _drop(d) is True and d._nonfinite_run == 0 and d.skips["nonfinite_drop_srcq"] == 1
    assert not sc._mb_slotq_active(0, 5)                            # TTL 0: stale at once
    assert _drop(d, job_id=3) is True and d.skips["nonfinite_drop_srcq"] == 2   # quarantined again, still no disable
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MB_SLOTQ_TTL_S", "600")
    e = _drv()
    assert _drop(e) is True and sc._mb_slotq_active(0, 5)
    assert e.disabled is None


def test_with_quarantine_reads_the_book_the_door_of_every_planner():
    d = _drv()
    # formhp-slotq-1111 (B3): a clean-source DOWN drop no longer books the source (it quarantines the slot); the source book is
    # populated by the leak/counting path. Test the door mechanism with a direct booking.
    sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2)
    fq.QUARANTINE.clear()                                           # ROOM-RAM-COPY lifted the shared set
    assert 314 in sc._with_quarantine(15, None) and 314 in sc._with_quarantine(15, frozenset({1}))
    assert sc._with_quarantine(14, None) is None                    # other layers untouched


# ----------------------------------------------------------------- (A5) the source book: what still governs it
def test_in_flight_jobs_of_a_booked_source_end_without_counting_nonfinite_drop_repeat():
    # formhp-srcbook-1111 (A5): jobs that were already in flight when their source was booked (job id < the booking's since_job)
    # end through the repeat branch -- every one of them returns True and counts into nonfinite_drop_repeat, NEVER into the
    # consecutive-disable counter, and the booking itself stands so the planners keep seeing the pair.
    d = _drv()
    sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2)         # since_job = d.next_job = 10
    for jid in range(4, 10):                                        # ids 4..9 < since_job: in flight, so not a leak
        fq.QUARANTINE.clear()                                       # ROOM-RAM-COPY lifts the shared set again and again
        assert _drop(d, job_id=jid) is True
    assert getattr(d, "_nonfinite_run", 0) == 0 and d.skips["nonfinite_drop_repeat"] == 6   # the repeat branch never sets the counter
    assert d.disabled is None                                       # the repeat path never switches the swap off
    assert 314 in sc._srcq_pins(15)                                 # the book still holds the pair (default TTL 600 s)


def test_a_repeat_booking_does_not_renew_the_source_deadline(monkeypatch):
    # formhp-srcbook-1111 (A5): the deadline comes from the FIRST booking only -- a repeat inside the window leaves it untouched
    # (``_srcq_book`` returns False and writes nothing), so the pair is gone at the OLD deadline even though a booking happened later.
    # ``_srcq_pins`` filters on the entry's own ``until`` (no ``_srcq_lift`` call needed to see the expiry).
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_SRCQ_TTL_S", "0.6")
    import time
    d = _drv()
    assert sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2) is True    # deadline = now + 0.6 s
    time.sleep(0.4)
    assert sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2) is False   # repeat inside the window: no renewal
    assert sc._srcq_pins(15) == frozenset({314})                               # 0.4 s in: still held
    time.sleep(0.4)                                                           # 0.8 s > the FIRST booking's deadline
    assert sc._srcq_pins(15) == frozenset()                                    # lifted by the old deadline, not by the repeat


def test_the_source_book_lifts_by_the_deadline_only(monkeypatch):
    # formhp-srcbook-1111 (A5): ONLY the deadline ends a booking -- TTL 0 is stale at once, and a NaN response's rescue
    # (``_nan_incident``) is not a lift event: ``_srcq_lift`` pops nothing while ``until`` lies in the future.
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_SRCQ_TTL_S", "0")
    d = _drv()
    assert sc.CascadeSwapDriver._srcq_book(d, 15, 314, "store", 2) is True
    assert sc._srcq_pins(15) == frozenset()                            # TTL 0: stale immediately
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_SRCQ_TTL_S", "600")
    e = _drv()                                                         # fresh driver -> fresh book (the book is module-global)
    assert sc.CascadeSwapDriver._srcq_book(e, 15, 314, "store", 2) is True
    assert sc._srcq_pins(15) == frozenset({314})
    e._nan_incident = types.SimpleNamespace(rescued=[(15, 314)])       # the NaN response rescued the pair
    sc.CascadeSwapDriver._srcq_lift(e)
    assert sc._srcq_pins(15) == frozenset({314})                       # the rescue does NOT lift the entry


def test_a_fresh_drop_of_a_clean_source_leaves_the_book_empty_and_repeat_is_not_counted_as_srcq():
    # formhp-srcbook-1111 (A5): the FIRST drop of a CLEAN source takes the SLOT branch -- the DOWN mailbox slot is quarantined,
    # the source stays out of the book (a hot expert must stay free to move up), and the source book's repeat counter is not
    # involved at all.
    d = _drv()
    assert _drop(d) is True
    assert not sc._SRCQ                                                # clean source: nothing booked
    assert sc._mb_slotq_active(0, 5)                                   # the slot seat0:5 carries the block instead
    assert d.skips.get("nonfinite_drop_repeat", 0) == 0                # slot branch, not the repeat branch


def _ring_world(L=16, E=200):
    d = _drv(L=L, E=E)
    tier = np.full((L, E), sc.TIER_HOST, np.int8)
    tier[7, 120:130] = sc.TIER_CPU
    cpu_row = np.full((L, E), -1, np.int32)
    cpu_row[7, 120:130] = np.arange(10)
    heat = np.zeros((L, E), np.float64)
    heat[7, 126] = 100.0
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier, slot_of=np.zeros((L, E), np.int32), cpu_row=cpu_row),
                                       heat=heat, cfg=types.SimpleNamespace(pinned={}))
    d.seat_of_tier = {1: 0}
    d._spares = lambda l, u: [5, 6]
    return d


def _ring_picked(d):
    pc = {"order": [1], "free": {(7, 1): 2}, "raw": {(7, 1): 2}, "held": None, "homes_used": set()}
    out, notes = [], []
    D._ring_fill(d, pc, lambda seat: True, d.executor.heat, d.executor.cfg.pinned, 16, out, notes)
    return {(int(m[0]), int(m[1])) for m in out}


def test_ring_fill_does_not_plan_a_booked_source():
    d = _ring_world()
    assert (7, 126) in _ring_picked(d)                              # the premise: the hottest CPU expert of the layer is the ring's pick
    D._srcq_book(d, 7, 126, "store", 2)
    assert (7, 126) not in _ring_picked(d)                          # booked: neither candidate nor victim of the ring


# --------------------------------------------------------------------------------- (B) the DOWN-GATE-DIAG line
def _diag_drv(gs_blk=None, gs_mb=(1.5, 1.5), slot_now=2, cpu_row_obj=None):
    d = _drv(slot=slot_now)
    blk = None if gs_blk is None else types.SimpleNamespace(gs13=torch.tensor(gs_blk, dtype=torch.float32),
                                                            gs2=torch.tensor(gs_blk, dtype=torch.float32))
    cpu = {} if cpu_row_obj is None else {15: {slot_now: cpu_row_obj}}     # store.cpu[layer][row], like HostSwapStore
    d.store = types.SimpleNamespace(host=types.SimpleNamespace(blocks={15: blk}), cpu=cpu)
    # formhp-hdrgap-1111 (A3): a mailbox row is [header _HDR_BYTES | payload] and codec.offsets are PAYLOAD-relative,
    # so the fake row carries the header in front of the two scale words.
    row = np.concatenate([np.zeros((1, sc._HDR_BYTES), np.uint8),
                          np.asarray(gs_mb, np.float32).view(np.uint8).reshape(1, 8)], axis=1)
    codec = types.SimpleNamespace(offsets={"gs13": (0, 4), "gs2": (4, 4)},
                                  shapes={"gs13": (1, torch.float32), "gs2": (1, torch.float32)})
    d.mailbox = types.SimpleNamespace(codec=codec, rows=lambda seat, direction, k0, n: row)
    return d


def _diag_line(d, caplog, down, msg=MAILBOX_MSG):
    job = _job(msg_id=9, down=down)
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    before = len(caplog.records)
    d._srcq_fresh = [(15, 314)]                                     # the drop booked the pair FRESH (the line speaks once per fresh pair)
    D._down_gate_diag(d, job, sc.ZeroGlobalsError(msg))
    ls = [r.getMessage() for r in caplog.records[before:] if "DOWN-GATE-DIAG" in r.getMessage()]
    assert len(ls) == 1
    return ls[0]



HOST_DOWN = [(0, 5, 15, 314, 0, 2), (0, 6, 15, 314, 0, 2)]         # (seat, k, layer, expert, SRC tier, slot / row)


def test_the_diag_blames_the_pack_when_the_source_read_clean(caplog):
    ln = _diag_line(_diag_drv([1.5, 1.5, 1.5, 1.5], (0.0, 0.0)), caplog, HOST_DOWN)   # src fine, mailbox row zeroed AFTER the pack
    assert "job=9 layer=15 expert=314 seat=0 k=5 k_pos=5 src_tier=host source=host-arena src_slot=2" in ln
    assert "src_gs13=1.5 src_gs2=1.5 mb_gs13=0 mb_gs2=0" in ln
    assert "tier_of=0 slot_of=2 verdict=PACK_OR_COPY job_down_n=2 k_series=5,6 k_gap=0 dup=1" in ln


def test_the_diag_blames_the_source_when_it_carries_the_zero(caplog):
    ln = _diag_line(_diag_drv([0.0, 0.0, 0.0, 0.0], (2.0, 2.0)), caplog, HOST_DOWN)   # zero in the 5090 slot already
    assert "src_gs13=0 src_gs2=0 mb_gs13=2 mb_gs2=2" in ln and "verdict=SOURCE_BAD" in ln


def test_the_diag_reads_the_cpu_store_row_for_a_cpu_source(caplog):
    # the desk's suspected shape: SRC tier CPU, an unfilled RESERVE row (zero scales, no bytes) -> the SOURCE is bad, not the pack
    row = types.SimpleNamespace(sg=0.0, su=0.0, sd=0.0, _reserve=True)
    ln = _diag_line(_diag_drv(None, (2.0, 2.0), cpu_row_obj=row), caplog, [(0, 0, 15, 314, 3, 2)])
    assert "seat=0 k=0 k_pos=0 src_tier=cpu source=store" in ln
    assert "src_cpu_row=2 src_sg=0 src_su=0 src_sd=0 row_has_bytes=0 mb_gs13=2 mb_gs2=2" in ln
    assert "verdict=SOURCE_BAD job_down_n=1" in ln


def test_the_diag_names_a_moved_home_a_clean_race_and_a_v100_source(caplog):
    ln = _diag_line(_diag_drv([1.5, 1.5, 1.5, 1.5], slot_now=4), caplog, HOST_DOWN)   # mirror: slot 4 now, read was from addr 2
    assert "tier_of=0 slot_of=4 verdict=MOVED" in ln
    ln2 = _diag_line(_diag_drv([1.5, 1.5, 1.5, 1.5]), caplog, HOST_DOWN)              # both sides clean, home unchanged
    assert "verdict=BOTH_OK" in ln2
    ln3 = _diag_line(_diag_drv(), caplog, [(0, 0, 15, 314, 4, 2)])                     # an external V100 seat as source
    assert "source=v100-up" in ln3 and "verdict=UNKNOWN_SRC job_down_n=1" in ln3      # the seat tier's own name is config-driven


def test_the_diag_stays_quiet_for_other_errors(caplog):
    d = _diag_drv([1.5, 1.5, 1.5, 1.5])
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    D._down_gate_diag(d, _job(down=[(0, 5, 15, 314, 0, 2)]), sc.ScaleNonfiniteError("spare CPU row(s) carry non-finite global scales"))
    assert not [r for r in caplog.records if "DOWN-GATE-DIAG" in r.getMessage()]   # only the DOWN mailbox gate's drops get the line


def test_the_diag_speaks_once_per_fresh_pair_only(caplog):
    d = _diag_drv([1.5, 1.5, 1.5, 1.5])
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    d._srcq_fresh = []                                              # a repeat / tolerated drop: nothing freshly booked
    D._down_gate_diag(d, _job(msg_id=9, down=HOST_DOWN), sc.ZeroGlobalsError(MAILBOX_MSG))
    assert not [r for r in caplog.records if "DOWN-GATE-DIAG" in r.getMessage()]


def test_the_diag_reads_the_cpu_row_from_the_down_entry_not_the_live_tables(caplog):
    row = types.SimpleNamespace(sg=0.0, su=0.0, sd=0.0, _reserve=True)
    d = _diag_drv(None, (2.0, 2.0), slot_now=4, cpu_row_obj=None)
    d.store = types.SimpleNamespace(host=d.store.host, cpu={15: {2: row}})      # the entry's row 2; the live table says 4 (moved)
    ln = _diag_line(d, caplog, [(0, 0, 15, 314, 3, 2)])
    assert "src_cpu_row=2" in ln and "verdict=SOURCE_BAD" in ln


# --------------------------------------------------------------------------------- call sites (behaviour is above; these keep the diag wired)
def test_the_call_sites_stand_in_the_source():
    with open(sc.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert src.count("CascadeSwapDriver._down_gate_diag(self, job_, exc)") == 1       # idle tick
    assert src.count("CascadeSwapDriver._down_gate_diag(self, job, exc)") == 2        # the busy handler, and the steps in front of a prompt
    assert "_la.tick(self)" not in src.split("def _srcq_book")[1].split("def _srcq_named")[0]    # no do-nothing audit request in the book


# --------------------------------------------------------------------------------- (C) the filter every ring / room / way-back / refill job passes
TH, TC, T4 = sc.TIER_HOST, sc.TIER_CPU, 4


def test_the_launch_filter_drops_a_booked_pair_whatever_planner_chose_it(caplog):
    d = _drv()
    D._srcq_book(d, 7, 126, "store", 2)
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    moves = [(7, 126, TC, 2, TH, 5), (7, 9, TC, 3, TH, 6)]           # a refill choosing the hottest CPU expert (the booked one) and another
    kept = D._srcq_filter_moves(d, moves, "back")
    assert kept == [(7, 9, TC, 3, TH, 6)]
    assert d.skips["srcq_filtered"] == 1 and d.skips.get("srcq_leak", 0) == 0     # filtered, NOT a leak
    assert any("SRCQ-FILTER back" in r.getMessage() for r in caplog.records)
    assert D._srcq_filter_moves(d, [(7, 9, TC, 3, TH, 6)], "back") == [(7, 9, TC, 3, TH, 6)]   # nothing booked in it: untouched


def test_a_move_that_needs_the_home_a_dropped_move_would_have_vacated_goes_with_it():
    d = _drv()
    D._srcq_book(d, 7, 126, "store", 2)
    moves = [(7, 126, T4, 11, TH, 5), (7, 40, TH, 5, T4, 11)]       # 126 leaves v100a slot 11, 40 would take that slot (a swap-in-place of a ladder job)
    assert D._srcq_filter_moves(d, moves, "ladder") == []           # without 126 leaving, slot 11 is not free: 40 stays where it is too
    assert D._srcq_filter_moves(d, [(7, 126, T4, 11, TH, 5), (7, 41, TH, 8, T4, 12)], "ladder") == [(7, 41, TH, 8, T4, 12)]   # an unrelated move survives


def test_launch_moves_starts_no_job_for_a_booked_pair_and_ring_launch_neither():
    d = _ring_world()
    D._srcq_book(d, 7, 126, "store", 2)
    d.next_job = 10
    d._launch = lambda job: (_ for _ in ()).throw(AssertionError("a job was launched"))
    assert D._launch_moves(d, [(7, 126, TC, 2, TH, 5)], "back") is False
    assert D._ring_launch(d, [(7, 126, TC, 2, TH, 5)], {"bdown": 0}) is False
    assert d.skips["srcq_filtered"] == 2 and d.next_job == 10


def test_a_booking_changes_the_aux_key_so_a_result_computed_before_it_is_stale():
    assert "srcq" in sc._AUX_KEY_NAMES and sc._AUX_KEY_NAMES[-1] == "srcq"
    d = _drv()
    g0 = sc._SRCQ_GEN[0]
    D._srcq_book(d, 15, 314, "store", 2)
    assert sc._SRCQ_GEN[0] == g0 + 1                                 # a fresh booking bumps the generation ...
    D._srcq_book(d, 15, 314, "store", 2)
    assert sc._SRCQ_GEN[0] == g0 + 1                                 # ... a repeat does not
    import inspect
    assert "int(_SRCQ_GEN[0])" in inspect.getsource(D._aux_key)


# --------------------------------------------------------------------------------- (D) a stored pair plan computed before a booking is stale
def _pre_drv():
    d = _drv()
    d.urgent_now = lambda: False
    d.room_now = lambda: False
    d.executor.ahead_victims = lambda: {}
    d.prewait_stats = {"stale": 0, "used": 0}
    d.settings = types.SimpleNamespace(background=False)
    d._plan_harvest = lambda: None
    d._pre_fp_ok = lambda fp, pre: True
    d._idle_plan_bound_s = lambda: 1.0
    d.ticks = 1
    return d


def test_the_pre_key_carries_the_booking_generation_and_a_stored_plan_before_a_booking_is_dropped(monkeypatch):
    monkeypatch.setattr(sc, "_plan_async_on", lambda: False)
    monkeypatch.setattr(sc, "_idle_plan_async_on", lambda: False)
    d = _pre_drv()
    key0 = D._pre_key(d)
    d._pre = (1, "fp", "RESULT", key0)                              # a pair plan computed (and keyed) BEFORE the booking
    assert D._take_pre(d, False) == "RESULT"                        # control: nothing booked since -> it is taken
    d._pre = (1, "fp", "RESULT", key0)
    D._srcq_book(d, 15, 314, "store", 2)                            # the DOWN gate books a source after the plan was computed
    assert D._pre_key(d) != key0 and D._pre_key(d)[-1] == sc._SRCQ_GEN[0]
    assert D._take_pre(d, False) is None                            # stale: re-planned, with the book in the pins - not launched and counted a false LEAK
    assert d.prewait_stats["stale"] == 1


def test_the_pre_key_line_stands_in_the_source():
    import inspect
    src = inspect.getsource(D._pre_key)
    assert src.count("int(_SRCQ_GEN[0])") == 3                      # all three returns carry the generation
