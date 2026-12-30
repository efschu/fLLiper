# SPDX-License-Identifier: Apache-2.0
"""formhp-swapbook-1102: the swap cascade's staging beside a prefill pass is booked at its measured size and never learned as the pass's
outside.

boot_weg2_dkrnfnvfp4bbar1sw311021103_e8e668f19b_1102_110326 (D.log line 7815-7819): FORMHP-PFPOOL PASS id=21 rows=7552 emptied=0
res_start 31124 peak_reserved 40113 pool 330 -> 5808 MiB: outside_gross 3511 - side books 395 (fill 84 + kv-ahead 55 + swap staging 256)
= outside 3116 MiB; its OUTTRACE at the peak: pass +6000, <formhp-swap-stage> +1534, <formhp-swap-lane_1> +1534 (the cascade's private
streams, 49-173 ms into the pass). The 64-row form inherited 3116 and every following decision ran "rows=64 ... need=3288 MiB
avail=2701 MiB ... outside 3116 (form k=1 rmax=64)".

CPU only (CUDA_VISIBLE_DEVICES=).
"""
from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pfpool as pp
from flliper.srt.layers.moe import formhp_swap_cascade as SC

MIB = 1 << 20
STAGE, LANE, PASS = 0x5A01, 0x5A02, 0x9001  # the stream handles of the swap worker, a lane, the pass


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    saved = (dict(pp._OUT_FORM), dict(pp._OUT_FORM_CLEAN), list(pp._OUTSIDE), dict(pp._LASTPASS), dict(pp._SIDE_STREAMS),
             dict(pp._SIDE_GROWTH))
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    pp._OUTSIDE[:] = []
    pp._SIDE_STREAMS.clear()
    pp._SIDE_GROWTH.update(swap=-1, pass_id=0)
    if hasattr(SC, "_PASS_STAGE_BOOK"):
        monkeypatch.setitem(SC._PASS_STAGE_BOOK, "bytes", None)
        fresh = ({"jobs": {}, "capped": set(), "uncapped": [], "untokened": 0, "untokened_said": False} if "jobs" in SC._STAGE_USE
                 else {"by_thread": {}, "capped": False, "uncapped": []})
        monkeypatch.setattr(SC, "_STAGE_USE", fresh)
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    monkeypatch.setattr(pp, "outside_trace_finish", lambda out, analysis=None: None)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PASS_CAP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", raising=False)
    yield
    pp._OUT_FORM.clear()
    pp._OUT_FORM.update(saved[0])
    pp._OUT_FORM_CLEAN.clear()
    pp._OUT_FORM_CLEAN.update(saved[1])
    pp._OUTSIDE[:] = saved[2]
    pp._LASTPASS.clear()
    pp._LASTPASS.update(saved[3])
    pp._SIDE_STREAMS.clear()
    pp._SIDE_STREAMS.update(saved[4])
    pp._SIDE_GROWTH.clear()
    pp._SIDE_GROWTH.update(saved[5])


def _lane_room(monkeypatch, active: bool) -> int:
    """The per-lane staging room the real ``staging_room_bytes`` gives a job that starts 49 ms into PASS id=21: the card's free room
    above the corridor floor that the pass had not grown into yet (free 4092, floor 1024 -> 3068 MiB, two lanes)."""
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (4092 * MIB, 32 * 1024 * MIB))
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1024 * MIB)
    monkeypatch.setattr(SC, "_general_cache_bytes", lambda dev: None)
    monkeypatch.setattr(SC, "_user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(SC, "_room_divisor", lambda: 2)
    monkeypatch.setattr(pp, "active", lambda: active)
    return SC.staging_room_bytes(torch.device("cuda", 0))


def _pass21(monkeypatch, lane_bytes: int, traced=True):
    """PASS id=21 as the boot recorded it -- res_start 31124, pool 330 -> 5808, peak 40113 MiB with the two swap streams at 1534 MiB each --
    re-cut for swap streams of ``lane_bytes`` each; its OUTTRACE analysis at the peak (the real analyze_trace over the segment events).
    Returns the reserved peak."""
    pp._LASTPASS.update(id=21, rows=7552, emptied=0, res_start=31124 * MIB, pool_start=330 * MIB, pool_after=5808 * MIB,
                        cache_start=2743 * MIB, creep=0, ctx_end=80064)
    t0 = 1_000_000
    ev = [{"action": "segment_alloc", "stream": PASS, "size": 6000 * MIB, "time_us": t0 + 153_000}]
    for i in range(8):  # 8 segments per swap stream
        part = lane_bytes // 8 + (lane_bytes % 8 if i == 0 else 0)
        ev.append({"action": "segment_alloc", "stream": STAGE, "size": part, "time_us": t0 + 49_000 + i})
        ev.append({"action": "segment_alloc", "stream": LANE, "size": part, "time_us": t0 + 54_000 + i})
    a = pp.analyze_trace(ev, t0, t0 + 13_072_000, PASS, [])
    monkeypatch.setattr(pp, "_ot_analysis", lambda: a if traced else None)
    return 40113 * MIB - 2 * 1534 * MIB + 2 * int(lane_bytes)


def _rows_after(outside_mib_expected=None):
    """The decision after PASS id=21 with the log's own terms: the pool's booked ratio 4.0498 MiB/row, the kept pass pool's credit
    (pool-kept-free 5755 MiB), the learned outside of the 64-row form, + kv staging 172 MiB; avail 2701 MiB (side books already out)."""
    def need(r: int) -> int:
        parts = pp.price_parts(r)
        credit = min(parts["ratio"], 5755 * MIB)
        return max(0, parts["pool"] - credit) + parts["outside"] + 172 * MIB

    return cf.fit_rows(16384, 2701 * MIB, 64, None, need=need), need


@pytest.fixture()
def priced(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 0)
    monkeypatch.setattr(pp, "mib_per_row", lambda rows=None: 4.0498)
    monkeypatch.setattr(pp, "line_mib", lambda r: None)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "context_term_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "widen_mib_per_row", lambda: None)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: False)
    monkeypatch.setattr(pp, "outside_clean_on", lambda: True)


def test_red_pass21_an_uncapped_staging_job_takes_the_passs_room_and_collapses_it_to_64_rows(monkeypatch, priced):
    """RED (FLLIPER_FORMHP_SWAP_PASS_CAP=0 = the line before this fix): the job sizes each lane to the room it sees -- 1534 MiB, as the
    boot's OUTTRACE recorded -- the outside learns 3116 MiB and the next decision is the log's 64 rows at need 3288 MiB."""
    pp.register_side_stream(STAGE)
    pp.register_side_stream(LANE)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PASS_CAP", "0")
    lane = _lane_room(monkeypatch, active=True)
    assert lane == 1534 * MIB
    peak = _pass21(monkeypatch, lane)
    assert peak == 40113 * MIB
    assert pp.note_outside(peak, 395 * MIB, swap_book=256 * MIB) >> 20 == 3116
    rows, need = _rows_after()
    assert need(64) >> 20 == 3288 and rows == 64


def test_green_pass21_the_capped_staging_keeps_the_outside_at_what_the_pass_took_and_the_width_returns(monkeypatch, priced):
    """GREEN: beside the pass the job gets its booked room (256 MiB, 128 per lane); the same pass's outside is 304 MiB -- the book
    (inside the side books 395) takes the staging out once -- and the next decision is wide."""
    pp.register_side_stream(STAGE)
    pp.register_side_stream(LANE)
    lane = _lane_room(monkeypatch, active=True)
    assert lane == 128 * MIB
    peak = _pass21(monkeypatch, lane)
    out = pp.note_outside(peak, 395 * MIB, swap_book=256 * MIB)
    assert out >> 20 == 3511 - 3068 + 256 - 395 == 304
    rows, need = _rows_after()
    assert rows >= 1024 and need(rows) <= 2701 * MIB - cf.plan_line_mib() * MIB  # 64 -> a wide chunk
    assert pp.STATS["swap_traced_mib"] == 256  # what ran = what was booked: the trace only names it
    # the swap's book of this pass: the room the chunk leaves, up to the uncapped measurement -- the chunk keeps its width
    left = 2701 * MIB - need(rows) - cf.plan_line_mib() * MIB
    book = cf.pass_swap_book(256 * MIB, 3056 * MIB, left)
    assert 256 * MIB <= book <= 256 * MIB + left and need(rows) + (book - 256 * MIB) <= 2701 * MIB - cf.plan_line_mib() * MIB


def test_the_swap_streams_come_off_the_outside_once_never_twice(monkeypatch, priced):
    """Review 26: ONE mechanism. The trace only RECORDS the swap streams; the outside is the same with and without it."""
    pp.register_side_stream(STAGE)
    pp.register_side_stream(LANE)
    monkeypatch.setattr(pp, "_OT_SEEN", {"passes": 100, "asked": 0})
    peak = _pass21(monkeypatch, 1534 * MIB, traced=True)
    traced = pp.note_outside(peak, 395 * MIB, swap_book=256 * MIB)
    assert pp._OT_SEEN["asked"] == pp.OUTTRACE_AFTER                       # qwen-1224: more than the price -- the next passes are traced, to say whose it is
    pp._LASTPASS.update(id=22)
    pp._OT_SEEN["asked"] = 0
    _pass21(monkeypatch, 1534 * MIB, traced=False)
    untraced = pp.note_outside(peak, 395 * MIB, swap_book=256 * MIB)
    assert traced == untraced == 3116 * MIB and pp._OT_SEEN["asked"] == 0  # the price has learned it; the bytes are read without the history


def _job_between_passes(monkeypatch, per_lane_items=192, item=8 * MIB):
    """One swap job BETWEEN passes (no cap): two lanes, each sizing one conversion batch through the real ``_device_chunk`` against the
    room the card has (3068 MiB above the floor, 1534 per lane)."""
    import threading

    import torch

    _lane_room(monkeypatch, active=False)
    begin, end, ctx = _stage_api()
    tok = begin()
    steps = []

    both = threading.Barrier(2)  # the two lanes alive together, as the persistent lane threads are (thread ids are reused after exit)

    def lane():
        with ctx(tok):
            steps.append(SC._device_chunk(torch.device("cuda", 0), per_lane_items, item))
            both.wait(5)

    th = [threading.Thread(target=lane) for _ in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    end(tok)
    return steps


def _stage_api():
    """(begin, end, token context) of the job measurement -- the review-28b token API, or the review-28 one (no tokens: begin/end reset
    one global sum) so the 28b tests run RED against it rather than erroring."""
    import contextlib

    begin = getattr(SC, "_stage_job_begin", None)
    if begin is None:
        return (lambda: None), (lambda t: 0), (lambda t: contextlib.nullcontext())
    tokctx = getattr(SC, "_stage_token", None)
    if tokctx is None:
        return begin, (lambda t: SC._stage_job_end()), (lambda t: contextlib.nullcontext())
    return begin, SC._stage_job_end, tokctx


def test_red_circularity_with_room_the_swap_stages_at_its_uncapped_size_beside_the_pass(monkeypatch):
    """Review 28 MUST. RED on the previous version (its book was learned only from capped passes, so the staging beside a pass
    could never exceed the constant 256 MiB = 128 per lane): a job between passes measures 2 x 1528 MiB; CHUNK-FIT, with room to
    spare after the chunk, books it; beside the pass the staging gets it."""
    assert _job_between_passes(monkeypatch) == [191, 191]  # 1534 MiB per lane // 8 MiB per conversion item
    meas = getattr(SC, "measured_uncapped_stage_bytes", lambda: 0)()
    assert meas == 2 * 191 * 8 * MIB
    book_fn = getattr(cf, "pass_swap_book", None)
    if book_fn is not None:
        SC.set_pass_stage_book(book_fn(256 * MIB, meas, 6000 * MIB))  # 6 GB left after the chunk
    lane = _lane_room(monkeypatch, active=True)
    assert lane == min(3068 * MIB, 2 * 191 * 8 * MIB) // 2  # the full measured staging, split by the lanes -- not 128 MiB


def test_a_tight_card_limits_the_staging_by_its_booking_never_by_a_constant(monkeypatch):
    _job_between_passes(monkeypatch)
    meas = SC.measured_uncapped_stage_bytes()
    SC.set_pass_stage_book(cf.pass_swap_book(256 * MIB, meas, 100 * MIB))  # the chunk leaves 100 MiB
    assert _lane_room(monkeypatch, active=True) == (356 * MIB) // 2
    SC.set_pass_stage_book(cf.pass_swap_book(256 * MIB, meas, 0))  # nothing left: the booked floor
    assert _lane_room(monkeypatch, active=True) == (256 * MIB) // 2
    assert cf.pass_swap_book(256 * MIB, 0, 6000 * MIB) == 256 * MIB  # nothing measured yet: the floor
    assert cf.pass_swap_book(256 * MIB, 3056 * MIB, -50 * MIB) == 256 * MIB  # an over-full card: the floor, never below


def test_a_capped_job_is_no_uncapped_measurement(monkeypatch):
    """A job whose steps the pass cap clipped measures the cap, not what the swap takes with room: not recorded."""
    import torch

    _job_between_passes(monkeypatch)
    first = SC.measured_uncapped_stage_bytes()
    tok = SC._stage_job_begin()
    with SC._stage_token(tok):
        _lane_room(monkeypatch, active=True)  # a pass in flight, book None -> the booked room 256 MiB caps the room
        SC._device_chunk(torch.device("cuda", 0), 192, 8 * MIB)
    SC._stage_job_end(tok)
    assert SC.measured_uncapped_stage_bytes() == first and len(SC._STAGE_USE["uncapped"]) == 1


def test_decide_books_the_swap_after_the_chunk_and_hands_it_to_the_cascade():
    from pathlib import Path

    src = Path(cf.__file__).read_text()
    body = src.split("    def decide(self", 1)[1].split("\n    def ", 1)[0]
    i_rows = body.index("rows, cap_note = self._price_guard(rows, priced_rows, avail, hull)")
    i_book = body.index("stage = pass_swap_book(stage, _SCb.measured_uncapped_stage_bytes(), left)")
    i_rec = body.index("self._side_books0 = int(fill + ahead + stage)")
    assert i_rows < i_book < i_rec and "_SCb.set_pass_stage_book(stage)" in body
    assert "stage = stage_book_bytes() if _swap_installed() else 0  # the FLOOR book" in src
    sc = Path(SC.__file__).read_text()
    assert sc.count("_note_stage_bytes(step * self.stride)  # formhp-swapbook-1102") == 3 and "_note_stage_bytes(step * int(per_item))" in sc


def test_an_untraced_pass_records_nothing(monkeypatch, priced):
    pp.register_side_stream(STAGE)
    peak = _pass21(monkeypatch, 1534 * MIB, traced=False)
    assert pp.note_outside(peak, 395 * MIB, swap_book=256 * MIB) >> 20 == 3116
    assert pp.STATS["swap_traced_mib"] == -1


def test_only_registered_side_streams_are_measured_against_the_swap_book():
    pp.register_side_stream(STAGE)
    a = {"at_peak": {PASS: 6000 * MIB, STAGE: 1534 * MIB, LANE: 1534 * MIB, 0x7777: 200 * MIB}}
    assert pp.side_growth_at_peak(a) == 1534 * MIB  # the lane is not registered here; an unknown stream stays outside
    pp.register_side_stream(LANE)
    assert pp.side_growth_at_peak(a) == 3068 * MIB
    assert pp.side_growth_at_peak(a, "other") == 0 and pp.side_growth_at_peak(None) is None
    a["at_peak"][STAGE] = -50 * MIB  # a stream that freed more than it cut in the window
    assert pp.side_growth_at_peak(a) == 1484 * MIB
    a["at_peak"][LANE] = -1600 * MIB
    assert pp.side_growth_at_peak(a) == 0  # never negative


def _room(monkeypatch, active: bool):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (10 * 1024 * MIB, 32 * 1024 * MIB))
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1024 * MIB)
    monkeypatch.setattr(SC, "_general_cache_bytes", lambda dev: None)
    monkeypatch.setattr(SC, "_user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(SC, "_room_divisor", lambda: 2)
    monkeypatch.setattr(pp, "active", lambda: active)
    return SC.staging_room_bytes(torch.device("cuda", 0))


def test_beside_a_pass_the_staging_takes_its_booked_room_and_between_passes_the_room(monkeypatch):
    assert _room(monkeypatch, active=False) == (9 * 1024 * MIB) // 2  # decode: the free room above the floor, per lane (unchanged)
    assert _room(monkeypatch, active=True) == (256 * MIB) // 2  # a prefill pass in flight: the booked 256 MiB, split by the lanes
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "512")
    assert _room(monkeypatch, active=True) == (512 * MIB) // 2  # the cap is the booked room, whatever it is set to
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PASS_CAP", "0")
    assert _room(monkeypatch, active=True) == (9 * 1024 * MIB) // 2  # Notaus: the room rule as before
    assert SC.pass_stage_cap_bytes() is None


def test_the_staging_and_lane_streams_are_registered_as_side_streams(monkeypatch):
    SC._register_side_stream(types.SimpleNamespace(cuda_stream=STAGE))
    assert pp._SIDE_STREAMS.get(STAGE) == "swap"
    SC._register_side_stream(types.SimpleNamespace(cuda_stream=0))  # no handle: nothing registered, never an error
    assert 0 not in pp._SIDE_STREAMS
    from pathlib import Path

    src = Path(SC.__file__).read_text()
    worker = src.split("def _worker(self, up: bool = False)", 1)[1].split("def _run_up", 1)[0]
    assert "stream = private_capture_stream(self.device)" in worker and "_register_side_stream(stream)" in worker
    assert src.count("tl.stream = private_capture_stream(dev)  # formhp-capstream-1102: lane stream, never pooled\n"
                     "                _register_side_stream(tl.stream)") == 1


def test_chunk_fit_hands_the_swap_part_to_the_outside_reading():
    from pathlib import Path

    src = Path(cf.__file__).read_text()
    assert "self._side_swap0 = int(stage)" in src
    assert 'swap_book=getattr(self, "_side_swap0", None))  # formhp-swapbook-1102' in src
    assert "stage = stage_book_bytes() if _swap_installed() else 0" in src


def _note_on_thread(ctx, tok, nbytes):
    import threading

    def run():
        with ctx(tok):
            SC._note_stage_bytes(nbytes)

    t = threading.Thread(target=run)
    t.start()
    t.join()


def test_review28b_a_late_note_of_the_previous_job_and_a_stranger_never_reach_the_current_sum():
    """Review 28b (RED on the review-28 version: one global per-thread sum that begin/end reset for everyone): a lane of job A that
    notes its peak after A ended, and a thread working for no job, do not change job B's sum."""
    import contextlib

    begin, end, ctx = _stage_api()
    a = begin()
    _note_on_thread(ctx, a, 100 * MIB)
    assert end(a) == 100 * MIB
    b = begin()
    _note_on_thread(ctx, a, 500 * MIB)  # A's lane, late: A's token is stale
    _note_on_thread(lambda t: contextlib.nullcontext(), None, 700 * MIB)  # no job at all
    _note_on_thread(ctx, b, 50 * MIB)
    assert end(b) == 50 * MIB
    assert SC.measured_uncapped_stage_bytes() == 100 * MIB  # max of (100, 50): the 500 / 700 never entered it


def test_review28b_overlapping_jobs_keep_their_own_sums():
    begin, end, ctx = _stage_api()
    a = begin()
    b = begin()  # B starts while A still runs
    import threading

    hold = threading.Barrier(2)
    done = threading.Event()

    def lane_b2():  # B's second lane: alive across A's end (thread ids are reused once a thread exits)
        hold.wait()
        done.wait(5)
        with ctx(b):
            SC._note_stage_bytes(40 * MIB)

    t = threading.Thread(target=lane_b2)
    t.start()
    hold.wait()
    _note_on_thread(ctx, a, 100 * MIB)
    _note_on_thread(ctx, b, 30 * MIB)
    assert end(a) == 100 * MIB  # A's sum alone; B's lane did not enter it, and B's begin did not wipe it
    done.set()
    t.join(5)
    assert end(b) == 70 * MIB  # B's two lanes; A's end did not wipe them


def test_review28c_the_commit_landing_on_the_scheduler_thread_counts_into_its_jobs_sum(monkeypatch):
    """Review 28c (RED on the 28b version: ``_land_inner`` ran unbound on the scheduler thread, its staged landing was dropped): the
    real ``_land_inner`` called from a thread WITHOUT a token sizes its landing through ``_device_chunk`` -- that step lands in the job's
    sum. (``_device_chunk`` is stubbed to note its step and stop: the landing's copy needs a card.)"""
    import threading
    import types

    import torch

    class _Stop(Exception):
        pass

    def chunk(dev, n, per_item):
        SC._note_stage_bytes(int(n) * int(per_item))
        raise _Stop()

    monkeypatch.setattr(SC, "_device_chunk", chunk)
    monkeypatch.setattr(SC, "_direct", lambda *a, **k: False)
    begin, end, ctx = _stage_api()
    tok = begin()
    job = types.SimpleNamespace(stage_tok=tok, land_bar=0, land_direct=0, land_chunks=0)
    blk = types.SimpleNamespace(w13=types.SimpleNamespace(device=torch.device("cuda", 0)))
    fake = types.SimpleNamespace(store=types.SimpleNamespace(host=types.SimpleNamespace(blocks={0: blk})),
                                 mailbox=types.SimpleNamespace(tensor=torch.zeros(0, dtype=torch.uint8)))
    if hasattr(SC.CascadeSwapDriver, "_land_inner_body"):
        fake._land_inner_body = lambda *a: SC.CascadeSwapDriver._land_inner_body(fake, *a)
    rows = torch.zeros((6, 1024), dtype=torch.uint8)
    out = []

    def scheduler_thread():  # no token bound here: the commit landing's own thread
        try:
            SC.CascadeSwapDriver._land_inner(fake, job, 0, [10, 11, 12, 13, 14, 15], rows, list(range(6)))
        except _Stop:
            out.append("staged")

    t = threading.Thread(target=scheduler_thread)
    t.start()
    t.join()
    assert out == ["staged"]
    assert end(tok) == 6 * 1024  # the landing's staging step is in the job's sum


def test_review28c_a_note_without_any_job_is_counted_and_named_once(caplog):
    import logging
    import threading

    assert SC.untokened_stage_notes() == 0
    with caplog.at_level(logging.WARNING, logger=SC.__name__):
        for _ in range(3):
            t = threading.Thread(target=lambda: SC._note_stage_bytes(64 * MIB))
            t.start()
            t.join()
    assert SC.untokened_stage_notes() == 3
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-STAGE untokened=" in r.getMessage()]
    assert len(lines) == 1 and "untokened=1 first at" in lines[0]  # once per boot
    tok = SC._stage_job_begin()
    SC._stage_job_end(tok)
    with SC._stage_token(tok):  # a STALE token is a finished job's late lane, not a missing binding: not counted
        SC._note_stage_bytes(64 * MIB)
    assert SC.untokened_stage_notes() == 3
    src = __import__("pathlib").Path(SC.__file__).read_text()
    assert "stage_untokened=%d stage_uncapped_mib=%d" in src  # the running count in every FORMHP-SWAP-SUMMARY line

