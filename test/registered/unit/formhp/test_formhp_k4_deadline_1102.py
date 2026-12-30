# SPDX-License-Identifier: Apache-2.0
"""strand 4 (02.11.): decode beside prefill the Basalt way -- chunk rows by decode DEADLINE, and a MEASURED decode-round booking.

Boot (image e8e668f19, boot_weg2_..._1102_110326.D.log, TP0):
  * a serial 9423-row chunk ran 3.4 s while a seat waited (gate turn after it: 17 rounds in 1859 ms) -- a multi-second
    stall; reads <= kReadAlone and whole-request passes (cr None) never gave the seats a round at all.
  * the "decode round beside the side read 1922 (measured p90)" booking came from ONE window: n=14 rounds over 20677 ms
    (rounds stopped, room/lend work ran until the first chunk closed the window), peak 30081 - end 28159 = 1922 MiB.
    The clean windows of that boot: 52, 64, 54, 214, 253, 12, 95 MiB.
  * ``#running-req: 0`` -- no seat decoded -- and the 1922 MiB stayed booked: every pass ran at 64 rows.
Serial prefill line of that boot (FORMHP-PREFILLCLOCK TP0): 64 rows ~540 ms, 9024 rows ~2220 ms -> a ~528 ms, b ~0.1875 ms/row.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest

from flliper.srt import formhp_chunk_fit as F
from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_round_transient as RT
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.model_executor import vram_peak_window as vpw
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
A_MS, B_MS = 528.0, 0.1875  # the serial line
ROUND_MS = 60.0


def chunk_ms(rows: int) -> float:
    return A_MS + B_MS * rows


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC") or k.startswith("FLLIPER_FORMHP_ROUND"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")  # stage 1 serial unless a test turns the side lane on
    P.reset_for_tests()
    RT.reset_for_tests()
    if hasattr(P, "reset_serial_rounds_for_tests"):
        P.reset_serial_rounds_for_tests()
    yield
    P.reset_for_tests()
    RT.reset_for_tests()
    if hasattr(P, "reset_serial_rounds_for_tests"):
        P.reset_serial_rounds_for_tests()


def _feed_serial_line():
    """Serial prefill rounds on the line (64 rows ~530-540 ms, 9024 rows ~2216-2220 ms), as FORMHP-PREFILLCLOCK hands them
    over (ChunkFit's line needs 8 rounds and a 2x width spread)."""
    note = getattr(P, "note_prefill_round", None)
    if note is None:
        return
    for rows, wall in ((64, 540.0), (64, 532.0), (9024, 2220.0), (9024, 2216.0), (6592, chunk_ms(6592)), (64, 530.0),
                       (9024, 2219.0), (64, 539.0), (4096, chunk_ms(4096))):
        note(rows, wall)


#: the serial rounds as they really were before: all wide (FORMHP-PREFILLCLOCK TP0, one per round)
BOOT_1103_SERIAL = ((7616, 4076.5), (8192, 2446.2), (6592, 2508.5), (9088, 2145.0), (9024, 2165.9), (9024, 2095.9),
                    (9024, 2063.3), (9024, 2171.2), (9024, 2206.1), (9024, 2172.4), (9024, 2213.0), (9024, 2250.8),
                    (9024, 2360.3), (9024, 2289.2), (9024, 2271.1), (9024, 2295.1), (9024, 2304.0), (9024, 2349.5),
                    (9423, 3402.4))


# ---------------------------------------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------------------------------------
class FM:
    def __init__(self, extend):
        self.e = extend

    def is_extend(self):
        return self.e

    def is_decode(self):
        return not self.e


class Batch:
    def __init__(self, reqs, extend, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = FM(extend)
        self.is_prefill_only = False
        self.chunked_req = chunked_req

    def is_empty(self):
        return not self.reqs


class Req:
    def __init__(self, rid, total):
        self.rid = rid
        self.origin_input_ids = list(range(total))
        self.prefix_indices = []
        self.extend_range = None


class _Fit:
    """A ChunkFit whose memory width is a number of MiB: ``avail`` less the side books the hook set."""

    def __init__(self, avail_mib: float, mib_per_row: float = 0.5):
        self.cap, self.page = 16384, 64
        self.avail, self.mpr = avail_mib, mib_per_row
        self.side_book_bytes = 0
        self.decides = 0
        self.last_room_grow = False

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        self.decides += 1
        room = max(0.0, self.avail - self.side_book_bytes / MIB)
        rows = int(room / self.mpr) // self.page * self.page
        return max(self.page, min(int(self.cap), rows))

    def room(self, rows_fit, remaining, decoding=False, **_facts):
        return None


def _sched(fit, seats: int, chunked=None, waiting=()):
    run = Batch([object() for _ in range(seats)], extend=False)
    return types.SimpleNamespace(_formhp_chunk_fit=fit, forward_ct=7, chunked_req=chunked, waiting_queue=list(waiting),
                                 page_size=64, running_batch=run, last_batch=None, enable_overlap=True, _formhp_solo=True)


# ---------------------------------------------------------------------------------------------------------------------------
# (1) chunk rows follow the decode deadline while a seat decodes
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.caps_width_only
def test_chunk_rows_follow_the_deadline_with_a_decoding_seat(monkeypatch):
    _feed_serial_line()
    fit = _Fit(avail_mib=40000)  # memory alone would run the full 16384-row cap: a 3.6 s stall
    s = _sched(fit, seats=1, chunked=Req("r", 202503))
    rows = H.chunk_fit_width(s, 16384)
    a, b = P.robust_line(P.serial_rounds())
    want = int(max((1000.0 - a) / b, a / b)) // 64 * 64  # deadline 1000 ms; the fixed cost never more than half a chunk
    assert rows == want, (rows, want, a, b)
    assert 2700 <= rows <= 2900  # the line: a/b ~ 2816 rows, ~1.06 s a chunk
    # a longer deadline -> wider chunks, by the same line
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DEADLINE_MS", "2000")
    fit2 = _Fit(avail_mib=40000)
    rows2 = H.chunk_fit_width(_sched(fit2, seats=1, chunked=Req("r", 202503)), 16384)
    assert rows2 == int((2000.0 - a) / b) // 64 * 64
    assert a + b * rows2 <= 2000.0


def test_memory_still_decides_when_it_is_narrower():
    _feed_serial_line()
    fit = _Fit(avail_mib=600)  # 1216 rows of memory: the deadline never widens a chunk
    rows = H.chunk_fit_width(_sched(fit, seats=2, chunked=Req("r", 50000)), 16384)
    assert rows == 1152


def test_noseedcap_a_seed_line_caps_nothing_the_memory_width_applies(monkeypatch):
    """formhp-noseedcap-1102 (230al: 'a=290 b=1.9499 n=1 src=seed_a_+_measured_b' capped every pass beside a decode at
    128-320 rows for 8+ minutes): no deadline cap from a seed line (no seeds) -- the memory width applies until the robust
    line exists. RED before: the seeded cap ((1000 - a) / b rows)."""
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_SEED_CAP", raising=False)
    P.note_prefill_round(320, 1235.0)  # the 230al state: one round, no line
    a, b, src = P.serial_line()
    assert src.startswith("seed")
    assert P.pass_deadline_rows(_sched(_Fit(avail_mib=40000), seats=2, chunked=Req("r", 328901)), 300000, 16384, 64) is None
    rows = H.chunk_fit_width(_sched(_Fit(avail_mib=40000), seats=2, chunked=Req("r", 328901)), 16384)
    assert rows == 16384  # the memory width, not 128-320 rows (package 2: equal parts need a priceable curve, review N2 -- a seed line has none: no split)


@pytest.mark.caps_width_only
def test_the_1103_serial_rounds_give_no_line_yet_the_seed_is_anchored_on_them(monkeypatch):
    """Every serial round before the side read was 6592-9423 rows (spread 1.43 < 2) -- ChunkFit has no line. The deadline
    then takes the seed's fixed cost with the slope those rounds measured, never the bare seed (b 0.15 -> 4672 rows = 1.4 s).
    Since formhp-noseedcap-1102 this seeded cap applies only with FLLIPER_FORMHP_PDCONC_SEED_CAP=1."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SEED_CAP", "1")
    for rows, wall in BOOT_1103_SERIAL:
        P.note_prefill_round(rows, wall)
    assert P.robust_line(P.serial_rounds()) is None
    a, b, src = P.serial_line()
    assert a == F.COPY_WAIT_SEED_LINE[0] and b > F.COPY_WAIT_SEED_LINE[1] and "measured b" in src
    rows = H.chunk_fit_width(_sched(_Fit(avail_mib=40000), seats=1, chunked=Req("r", 202503)), 16384)
    assert rows == int((1000.0 - a) / b) // 64 * 64
    assert chunk_ms(rows) <= 1200.0, chunk_ms(rows)  # on the boot's true line: ~1.15 s, not 3.4 s (9423 rows) nor 1.4 s (bare seed)


def test_a_chunk_beside_the_seats_on_the_side_lane_is_not_narrowed(monkeypatch):
    """Stage 1b-S: the seats decode WHILE the chunk runs on thread B (Basalt prompt_read.cpp:16-142) -- the chunk holds no round
    back, the deadline does not narrow it (the lend cap of 1216 slots bounds its loan, Basalt prompt.cpp:144-153)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "1")
    _feed_serial_line()
    RT.note(200 * MIB, 1)
    fit = _Fit(avail_mib=40000)
    rows = H.chunk_fit_width(_sched(fit, seats=1, chunked=Req("r", 202503)), 16384)
    assert rows == 16384  # memory decides (40000 MiB less the 200 MiB round booked beside it covers the cap)
    assert fit.side_book_bytes == 200 * MIB


@pytest.mark.caps_width_only
def test_a_side_lane_that_declined_runs_the_next_chunk_serially_under_the_deadline(monkeypatch):
    """The side driver said "off" for its last chunk (a missing adapter, ``FORMHP-PDCONC side=off why=...``): the next chunk runs
    on the scheduler thread, so the seats wait for it -- the deadline narrows it."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "1")
    _feed_serial_line()
    RT.note(200 * MIB, 1)
    s = _sched(_Fit(avail_mib=40000), seats=1, chunked=Req("r", 202503))
    s._formhp_pdconc_side = types.SimpleNamespace(disabled_why="", last_kind="off")
    rows = H.chunk_fit_width(s, 16384)
    a, b = P.robust_line(P.serial_rounds())
    assert rows == int(max((1000.0 - a) / b, a / b)) // 64 * 64


# ---------------------------------------------------------------------------------------------------------------------------
# (1) no stall longer than the deadline: the real gate + the real width hook, driven like the overlap loop
# ---------------------------------------------------------------------------------------------------------------------------
def _drive(reqs, seats=1, max_iter=4000):
    """Each iteration asks the gate, then runs a prefill pass (width from ``chunk_fit_width``, wall from the line) or one
    decode round. Returns (kinds, the longest wait of the seats between two decode rounds in ms, prefill tok/s)."""
    t = [0.0]
    P.reset_for_tests(lambda: t[0] / 1e3)
    P.state().selftested = True
    s = _sched(_Fit(avail_mib=40000), seats=seats, waiting=list(reqs))
    kinds, last_round_end, worst, rows_done = [], 0.0, 0.0, 0
    for _ in range(max_iter):
        lb = s.last_batch
        if lb is not None and s.chunked_req is not None and lb.forward_mode.is_extend():
            lb.reqs = [r for r in lb.reqs if r is not s.chunked_req]  # get_next_batch_to_run's merge filter, BEFORE the gate
        held = P.decode_turn(s, s.running_batch, s.last_batch)
        cur = s.chunked_req or (s.waiting_queue[0] if s.waiting_queue else None)
        if not held and cur is not None:
            width = H.chunk_fit_width(s, 16384)  # a new request is still waiting_queue[0] here (pass_shape_forecast)
            if s.chunked_req is None:
                s.waiting_queue.pop(0)
            n = min(width, len(cur.origin_input_ids) - len(cur.prefix_indices))
            cur.extend_range = Range(len(cur.prefix_indices), len(cur.prefix_indices) + n)
            cur.prefix_indices = list(range(len(cur.prefix_indices) + n))
            s.chunked_req = None if len(cur.prefix_indices) >= len(cur.origin_input_ids) else cur
            s.last_batch = Batch([cur], extend=True, chunked_req=s.chunked_req)
            kinds.append("P")
            t[0] += chunk_ms(n)
            rows_done += n
            continue
        if cur is None and not held:
            break
        worst = max(worst, t[0] - last_round_end)
        t[0] += ROUND_MS
        last_round_end = t[0]
        s.last_batch = Batch(s.running_batch.reqs, extend=False)
        kinds.append("D")
    return "".join(kinds), worst, rows_done / max(t[0] / 1e3, 1e-9)


@pytest.mark.caps_width_only
def test_no_stall_longer_than_the_deadline_beside_a_long_read():
    _feed_serial_line()
    kinds, worst, _tps = _drive([Req("long", 60000)])
    assert "PP" not in kinds, kinds
    # deadline 1000 ms below 2a: one chunk of a/b rows, ~1.06 s -- formhp-pdtail-1103 (decision 03.11.):
    # the last chunk may carry the remainder's tail when that overruns the deadline by <= TAIL_OVERRUN_FRAC x deadline
    assert worst <= 2 * A_MS + B_MS * 64 + P.TAIL_OVERRUN_FRAC * P.deadline_ms() + 1.0, worst


@pytest.mark.caps_width_only
def test_no_stall_longer_than_the_deadline_behind_reads_that_run_alone():
    """Reads <= kReadAlone (16384) and whole-request passes: before, the seats waited for all of them back to back
    (``#queue-req: 7`` agent prompts of 7423 rows each)."""
    _feed_serial_line()
    kinds, worst, _tps = _drive([Req("a", 16000), Req("b", 7423), Req("c", 7423)])
    assert "PP" not in kinds, kinds
    assert worst <= 2 * A_MS + B_MS * 64 + P.TAIL_OVERRUN_FRAC * P.deadline_ms() + 1.0, worst   # deadline + the bounded tail share


def test_the_deadline_switch_restores_the_old_order(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DEADLINE_MS", "0")
    _feed_serial_line()
    kinds, worst, _tps = _drive([Req("a", 16000), Req("b", 7423)])
    assert kinds.startswith("PP"), kinds


# ---------------------------------------------------------------------------------------------------------------------------
# (2) the booking is measured, not flat
# ---------------------------------------------------------------------------------------------------------------------------
class _FakeCuda:
    def __init__(self):
        self.a = self.r = self.pa = self.pr = 0

    def alloc(self, n):
        self.a += n
        self.r = max(self.r, self.a)
        self.pa = max(self.pa, self.a)
        self.pr = max(self.pr, self.r)

    def free(self, n):
        self.a -= n

    def memory_stats(self):
        return {"allocated_bytes.all.peak": self.pa, "reserved_bytes.all.peak": self.pr,
                "allocated_bytes.all.current": self.a, "reserved_bytes.all.current": self.r}

    def reset_peak_memory_stats(self):
        self.pa, self.pr = self.a, self.r

    def mem_get_info(self):
        return (32 << 30) - self.r, 32 << 30


class _Mode:
    def __init__(self, decode):
        self._d = decode

    def is_decode(self):
        return self._d

    def is_extend(self):
        return not self._d

    def is_target_verify(self):
        return False


class _FB:
    def __init__(self, bs=1, decode=True):
        self.forward_mode = _Mode(decode)
        self.batch_size = bs


_WIN_KEYS = ("side_dirty", "last_tick", "gaps", "open_tick", "head_gap", "sub", "carry_alloc", "carry_reserved", "pass_dirty",
             "cuda_override")


@pytest.fixture
def win(monkeypatch):
    monkeypatch.setattr(vpw, "_enabled", lambda: True)
    monkeypatch.setattr(vpw, "_capturing", lambda cuda: False)
    monkeypatch.setattr(vpw, "_round_every", lambda: 10 ** 9)
    import flliper.srt.model_executor.vram_family_census as vfc

    monkeypatch.setattr(vfc, "_rank_of", lambda runner: 0)
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(P, "side_chunk_in_flight", lambda: False)
    clk = [1000.0]
    monkeypatch.setattr(vpw, "_now", lambda: clk[0], raising=False)  # the gap rule's clock
    for k in _WIN_KEYS:
        vpw._STATE.pop(k, None)
    vpw._STATE["rounds"] = 0
    vpw._STATE["t0"] = None
    vpw._STATE["start_alloc"] = None
    yield clk
    for k in _WIN_KEYS:
        vpw._STATE.pop(k, None)
    vpw._STATE["rounds"] = 0


_EXT = types.SimpleNamespace(forward_mode=_Mode(False), batch_size=1, input_ids=types.SimpleNamespace(shape=(64,)))


def _round_window(cu, clk, rounds, transient_mib, gap_after_s=0.0, round_s=0.06, end_extra_mib=0, pass_inside=False):
    """``rounds`` decode rounds back to back, then ``gap_after_s`` of other work (its peak ``transient_mib`` above what stays), then
    a chunk: ``open_extend_window`` at its start closes the round window (the Form B path, extend_trim.py:895 -- the
    chunk record held window_ms=1), its forward end closes the chunk window. ``pass_inside``: the pass itself takes the transient
    and no open_extend_window ran before it (the pass is inside the round window its forward end closes)."""
    if vpw._STATE.get("start_alloc") is None:
        vpw._STATE["start_alloc"] = cu.a
        cu.reset_peak_memory_stats()
    for _ in range(rounds):
        clk[0] += round_s
        vpw.on_forward_end(object(), _FB(1, True), cu)
    clk[0] += gap_after_s
    cu.alloc(transient_mib * MIB)
    cu.free((transient_mib - end_extra_mib) * MIB)
    if not pass_inside:
        vpw.open_extend_window(cu, 0)
    vpw.on_forward_end(object(), _EXT, cu)


def test_repro_1103_the_idle_window_with_room_work_is_no_decode_round(win):
    """n=14 rounds, then 20 s without a round (room converge / lend / staging), peak 30081 end 28159 -> 1922 MiB
    noted as a decode round; with the 7 clean windows it was the 8th value and the p90 of 8 is their max."""
    clk = win
    cu = _FakeCuda()
    cu.alloc(27895 * MIB)
    for tr in (52, 64, 54, 214, 253, 12, 95):  # the boot's clean windows
        _round_window(cu, clk, 12, tr, gap_after_s=0.0)
    _round_window(cu, clk, 14, 1922, gap_after_s=20.0)
    assert RT.max_bytes() == 253 * MIB, RT.max_bytes() // MIB
    assert RT.book_bytes(True, 1) == 253 * MIB


def test_rounds_back_to_back_with_their_own_slow_rounds_still_count(win):
    """Beside cold experts a round takes 200-240 ms (230z5): a window of slow rounds is a clean measurement."""
    clk = win
    cu = _FakeCuda()
    cu.alloc(30000 * MIB)
    _round_window(cu, clk, 20, 400, gap_after_s=0.0, round_s=0.24)
    assert RT.count() == 1 and RT.max_bytes() == 400 * MIB


def test_no_seat_decodes_nothing_is_booked_beside_the_side_read(monkeypatch):
    """on: ``#running-req: 0`` while the side read stayed live -- the 1922 MiB stayed booked and every pass ran 64 rows.
    Basalt runs decode windows beside the read only while ``batch_on()`` (prompt_read.cpp:109)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "1")
    monkeypatch.setattr(P, "side_read_active", lambda: True)
    RT.note(1922 * MIB, 1)
    s = _sched(_Fit(4000), seats=0, chunked=Req("r", 194311))
    assert P.side_round_book_bytes(s, 194311) == 0
    s1 = _sched(_Fit(4000), seats=1, chunked=Req("r", 194311))
    assert P.side_round_book_bytes(s1, 194311) == 1922 * MIB  # a decoding seat: its measured round is booked


# ---------------------------------------------------------------------------------------------------------------------------
# (1)+(2) a prefill with no decoding seat keeps the full width
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_no_decode_prefill_gets_full_width(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "1")
    monkeypatch.setattr(P, "side_read_active", lambda: True)  # the side read outlived its seats
    _feed_serial_line()
    RT.note(1922 * MIB, 1)
    fit = _Fit(avail_mib=8192)  # 16384 rows at 0.5 MiB/row -- unless 1922 MiB are booked for a round nobody runs
    rows = H.chunk_fit_width(_sched(fit, seats=0, chunked=Req("r", 194311)), 16384)
    assert fit.side_book_bytes == 0
    assert rows == 16384


def test_a_no_decode_prefill_serial_gets_full_width():
    _feed_serial_line()
    fit = _Fit(avail_mib=40000)
    rows = H.chunk_fit_width(_sched(fit, seats=0, waiting=[Req("w", 60000)]), 16384)
    assert rows == 16384


def test_review27_a_serial_pass_inside_the_round_window_is_no_decode_round(win):
    """Review 27 item 2 (n=51 in 5 s, 2670 MiB -- a 7552-row pass inside the window booked as decode): rounds back
    to back, no gap, but the pass's transient lands in the window its forward end closes."""
    clk = win
    cu = _FakeCuda()
    cu.alloc(28000 * MIB)
    _round_window(cu, clk, 51, 2670, pass_inside=True)
    assert RT.count() == 0
    _round_window(cu, clk, 51, 120)  # closed at the pass's start: clean
    assert RT.count() == 1 and RT.max_bytes() == 120 * MIB


def test_review27_a_long_read_under_continuous_decode_starts_the_side_lane(win, monkeypatch):
    """Review 27 MUST: a long read that starts while a seat decodes runs serially until a decode round's transient is measured
    -- but every round window of that serial read holds a pass and ~1 s gaps, with 5 rounds a turn: none is clean, the meter never
    measures, the lane never starts. The decode TURN measures itself (vram_peak_window sub-window) -> after the first turn the
    lane takes the read."""
    clk = win
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "1")
    cu = _FakeCuda()
    cu.alloc(28000 * MIB)
    vpw._STATE["cuda_override"] = cu
    _feed_serial_line()
    t = [0.0]
    P.reset_for_tests(lambda: t[0] / 1e3)
    P.state().selftested = True
    req = Req("long", 202503)
    s = _sched(_Fit(avail_mib=40000), seats=1, waiting=[req])
    assert not P.side_takes_chunk(s, 202503)  # nothing measured yet: serial
    chunks = 0
    for _ in range(400):
        lb = s.last_batch
        if lb is not None and s.chunked_req is not None and lb.forward_mode.is_extend():
            lb.reqs = [r for r in lb.reqs if r is not s.chunked_req]
        if P.decode_turn(s, s.running_batch, s.last_batch):
            dt = 0.1  # a decode round beside cold experts (turn: 17 rounds in 1859 ms)
            t[0] += dt * 1e3
            clk[0] += dt
            cu.alloc(120 * MIB)
            cu.free(120 * MIB)
            vpw.on_forward_end(object(), _FB(1, True), cu)
            s.last_batch = Batch(s.running_batch.reqs, extend=False)
            continue
        if chunks == 3:
            break
        width = H.chunk_fit_width(s, 16384)
        if s.chunked_req is None:
            s.waiting_queue.pop(0)
        n = min(width, len(req.origin_input_ids) - len(req.prefix_indices))
        req.extend_range = Range(len(req.prefix_indices), len(req.prefix_indices) + n)
        req.prefix_indices = list(range(len(req.prefix_indices) + n))
        s.chunked_req = req
        ms = chunk_ms(n)
        t[0] += ms
        clk[0] += ms / 1e3  # the chunk runs inside the round window (no open_extend_window): ~1 s gap + its transient
        cu.alloc(3000 * MIB)
        cu.free(3000 * MIB)
        vpw.on_forward_end(object(), _EXT, cu)
        s.last_batch = Batch([req], extend=True, chunked_req=req)
        chunks += 1
    assert RT.measured(), "no decode transient measured over a serial read: the side lane would never start"
    assert RT.max_bytes() == 120 * MIB  # the rounds' own transient, never the chunk's 3000 MiB
    assert P.side_takes_chunk(s, 202503 - 3 * 2816)


def test_review27_the_turn_bracket_keeps_the_open_windows_peak(win):
    """The turn re-bases the counter inside an open round window: the window still reads the peak it had before the turn."""
    clk = win
    cu = _FakeCuda()
    cu.alloc(28000 * MIB)
    vpw._STATE["start_alloc"] = cu.a
    cu.reset_peak_memory_stats()
    for _ in range(10):
        clk[0] += 0.05
        vpw.on_forward_end(object(), _FB(1, True), cu)
    cu.alloc(300 * MIB)
    cu.free(300 * MIB)
    vpw.begin_sub_window(cu)
    for _ in range(4):
        clk[0] += 0.05
        cu.alloc(90 * MIB)
        cu.free(90 * MIB)
        vpw.on_forward_end(object(), _FB(1, True), cu)
    m = vpw.end_sub_window(cu)
    assert m["transient"] == 90 * MIB and m["dirty"] == "" and m["rounds"] == 4
    vpw.open_extend_window(cu, 0)
    assert RT.max_bytes() == 300 * MIB  # the window (14 rounds) kept its pre-turn peak


# ---------------------------------------------------------------------------------------------------------------------------
# review 27b: the serial line is robust against slow rounds, and fed only by plain serial chunks
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.caps_width_only
def test_review27b_a_slow_round_does_not_lift_the_fixed_cost():
    """tokens=64 wall_ms=4140.9 (a 64-row round 4.1 s) and pass id=21 (7552 rows in 12.85 s). Least squares let them lift a
    -> the a/b floor -> every serial pass ~2a long exactly when the host is slow. The robust line keeps a and b."""
    _feed_serial_line()
    a0, b0 = P.serial_line()[:2]
    for rows, wall in ((64, 4140.9), (64, 3269.9), (7552, 12850.0)):
        P.note_prefill_round(rows, wall)
    a1, b1 = P.serial_line()[:2]
    assert abs(a1 - a0) <= 0.05 * a0 and abs(b1 - b0) <= 0.05 * b0, (a0, b0, a1, b1)
    assert abs(a1 - A_MS) <= 30.0 and abs(b1 - B_MS) <= 0.01
    rows = H.chunk_fit_width(_sched(_Fit(avail_mib=40000), seats=1, chunked=Req("r", 202503)), 16384)
    assert chunk_ms(rows) <= 2 * A_MS + 64 * B_MS + 60.0, rows  # the deadline still holds on the true line (~1.06 s)
    ols = F.chunk_line(P.serial_rounds())
    assert ols is not None and (ols[0] > 1.3 * a1 or ols[1] > 1.3 * b1)  # what least squares made of the same rounds


def test_review27b_the_robust_fixed_cost_estimate_itself_ignores_slow_rounds_under_both_width_rules():
    """p2wide-1103 review follow-up: the 27b test above checks the robust fixed cost through the (capped) WIDTH, so under FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH=0 (the
    default of the line, no width cap) it does not run. The robust line (a, b) still feeds the PREDICTION there (the promise of the pass carries it, the IMPL_GAP check
    and the K2 price read it), so it is checked directly, under capw1 and capw0: the same slow rounds (a 64-row round 4.1 s, a 7552-row pass 12.85 s) lift
    neither a nor b of ``serial_line``, and the promise of the next decision carries the robust line, not the least-squares one."""
    _feed_serial_line()
    a0, b0 = P.serial_line()[:2]
    for rows, wall in ((64, 4140.9), (64, 3269.9), (7552, 12850.0)):
        P.note_prefill_round(rows, wall)
    a1, b1 = P.serial_line()[:2]
    assert abs(a1 - a0) <= 0.05 * a0 and abs(b1 - b0) <= 0.05 * b0, (a0, b0, a1, b1)
    assert abs(a1 - A_MS) <= 30.0 and abs(b1 - B_MS) <= 0.01
    ols = F.chunk_line(P.serial_rounds())
    assert ols is not None and (ols[0] > 1.3 * a1 or ols[1] > 1.3 * b1), ols     # what least squares made of the same rounds: it WOULD have been lifted
    H.chunk_fit_width(_sched(_Fit(avail_mib=40000), seats=1, chunked=Req("r", 202503)), 16384)
    pr = dict(P._PROMISE)
    assert pr, "the decision left no promise"
    assert abs(float(pr["a"]) - a1) <= 0.05 * a1 and abs(float(pr["b"]) - b1) <= 0.05 * max(b1, 1e-9), (pr.get("a"), pr.get("b"), a1, b1)   # the promise carries the robust line
    if not P.deadline_caps_width():
        assert pr.get("rule") == "nocap", pr.get("rule")


def test_review27b_only_plain_serial_chunks_feed_the_line(monkeypatch):
    """A round with a swap job between plan and commit, an expert fill in flight, a prefill-graph replay or a layer-prefill window
    is named by reason (no begin latch here: the end state decides). formhp-k5-line-1102: swap / fill rounds -- the normal serial pass
    under expert streaming (boot 145213: 0 plain passes of 993) -- now FEED the robust line; graph / layerpf stay out. With
    FLLIPER_FORMHP_PDCONC_LINE_ACTIVE=0 the review-27b rule (plain rounds only) as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", "0")
    from flliper.srt import formhp_layerpf as LP
    from flliper.srt import formhp_pfgraph as PG

    monkeypatch.setattr(P, "_swap_sig", lambda: (True, 5))
    P.note_prefill_round(64, 4140.9)
    monkeypatch.setattr(P, "_swap_sig", lambda: (False, 5))
    monkeypatch.setattr(P, "_fill_sig", lambda: (True, 0))
    P.note_prefill_round(7552, 12850.0)
    monkeypatch.setattr(P, "_fill_sig", lambda: (False, 0))
    monkeypatch.setattr(PG, "active", lambda: True)
    P.note_prefill_round(64, 300.0)
    monkeypatch.setattr(PG, "active", lambda: False)
    monkeypatch.setattr(LP, "last_pass", lambda: {"rows": 9024, "k": 3, "rmax": 3008, "id": 7})
    P.note_prefill_round(9024, 5000.0)
    assert P.serial_rounds() == []
    assert P._SERIAL_SKIPS == {"swap": 1, "fill": 1, "graph": 1, "layerpf": 1}
    P.note_prefill_round(4096, chunk_ms(4096))  # a plain serial chunk
    assert P.serial_rounds() == [(4096, chunk_ms(4096))]
    # formhp-k5-line-1102 (default): the same rounds -- swap and fill enter the line, graph and layerpf stay out
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE")
    P.reset_serial_rounds_for_tests()
    monkeypatch.setattr(P, "_swap_sig", lambda: (True, 5))
    P.note_prefill_round(64, 4140.9)
    monkeypatch.setattr(P, "_swap_sig", lambda: (False, 5))
    monkeypatch.setattr(P, "_fill_sig", lambda: (True, 0))
    P.note_prefill_round(7552, 12850.0)
    monkeypatch.setattr(P, "_fill_sig", lambda: (False, 0))
    monkeypatch.setattr(PG, "active", lambda: True)
    P.note_prefill_round(64, 300.0)
    monkeypatch.setattr(PG, "active", lambda: False)
    P.note_prefill_round(9024, 5000.0)
    assert P.serial_rounds() == [(64, 4140.9), (7552, 12850.0)]
    assert P._SERIAL_IN_LINE == {"swap": 1, "fill": 1} and P._SERIAL_SKIPS == {"graph": 1, "layerpf": 1}


# ---------------------------------------------------------------------------------------------------------------------------
# review 27c: activity latched over the round; the deadline's intercept is the median; each pass against the promise
# ---------------------------------------------------------------------------------------------------------------------------
class _Sig:
    def __init__(self, v):
        self.v = v

    def __call__(self):
        return self.v


def _round(monkeypatch, start, end, rows=4096, wall=None):
    """One PREFILLCLOCK round: swap / fill / room signatures at its begin, then at its end."""
    sw, fi, ro = _Sig(start[0]), _Sig(start[1]), _Sig(start[2])
    monkeypatch.setattr(P, "_swap_sig", sw)
    monkeypatch.setattr(P, "_fill_sig", fi)
    monkeypatch.setattr(P, "_room_sig", ro)
    getattr(P, "note_round_begin", lambda: None)()
    sw.v, fi.v, ro.v = end
    P.note_prefill_round(rows, chunk_ms(rows) if wall is None else wall)


IDLE = ((False, 5), (False, 3), (False, (1, 1, 1)))


def test_review27c_a_swap_job_that_ended_inside_the_round_excludes_it(monkeypatch):
    """The latch classes the round as swap (formhp-k5-line-1102: a swap round now enters the line, counted as such; switch 0: out)."""
    _round(monkeypatch, ((True, 5), IDLE[1], IDLE[2]), IDLE, wall=4140.9)  # active at the start, done before the end
    assert P.serial_rounds() == [(4096, 4140.9)] and P._SERIAL_IN_LINE == {"swap": 1} and P._SERIAL_SKIPS == {}
    P.reset_serial_rounds_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", "0")
    _round(monkeypatch, ((True, 5), IDLE[1], IDLE[2]), IDLE, wall=4140.9)
    assert P.serial_rounds() == [] and P._SERIAL_SKIPS == {"swap": 1}


def test_review27c_a_swap_job_planned_and_committed_inside_the_round_excludes_it(monkeypatch):
    _round(monkeypatch, IDLE, ((False, 6), IDLE[1], IDLE[2]), wall=4140.9)  # never seen active, but the job counter moved
    assert P.serial_rounds() == [(4096, 4140.9)] and P._SERIAL_IN_LINE == {"swap": 1} and P._SERIAL_SKIPS == {}
    P.reset_serial_rounds_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", "0")
    _round(monkeypatch, IDLE, ((False, 6), IDLE[1], IDLE[2]), wall=4140.9)
    assert P.serial_rounds() == [] and P._SERIAL_SKIPS == {"swap": 1}


def test_review27c_activity_that_starts_after_the_round_does_not_exclude_it(monkeypatch):
    """A fill / room owed that shows only at the round's end (no completed event inside) started after it: the round is plain."""
    _round(monkeypatch, IDLE, (IDLE[0], (True, 3), (True, (1, 1, 1))))
    assert P.serial_rounds() == [(4096, chunk_ms(4096))] and P._SERIAL_SKIPS == {}


def test_review27c_a_grow_inside_the_round_excludes_it(monkeypatch):
    _round(monkeypatch, IDLE, (IDLE[0], IDLE[1], (False, (2, 1, 1))))
    assert P.serial_rounds() == [] and P._SERIAL_SKIPS == {"room": 1}


def test_review27c_the_intercept_is_the_median_so_a_typical_pass_meets_the_deadline():
    """Serial walls scatter around the line by +-100 ms: the lower quartile priced a typical pass 100 ms short -> the deadline width
    overshot 1 s by ~100 ms on every typical pass. The median keeps the promise for the typical pass."""
    for rows in (64, 2048, 4096, 9024):
        for d in (-100.0, 0.0, 100.0):
            P.note_prefill_round(rows, chunk_ms(rows) + d)
    a, b, _src = P.serial_line()
    assert abs(a - A_MS) <= 5.0 and abs(b - B_MS) <= 0.002, (a, b)
    rows, _why = P.deadline_rows(1500.0, a, b, 64, 16384)
    assert chunk_ms(rows) <= 1500.0  # the typical pass at that width stays inside the deadline


@pytest.mark.caps_width_only
def test_review27c_each_serial_pass_is_logged_against_the_deadline(caplog):
    _feed_serial_line()
    s = _sched(_Fit(avail_mib=40000), seats=1, chunked=Req("r", 202503))
    with caplog.at_level("INFO", logger="flliper.srt.managers.scheduler"):
        rows = P.pass_deadline_rows(s, 202503, 16384, 64)
        P.note_prefill_round(rows, 1180.0)
    lines = [m for m in caplog.messages if "DEADLINE pass" in m]
    assert len(lines) == 1, caplog.messages
    assert f"rows={rows} wall_ms=1180" in lines[0] and "deadline_ms=1000" in lines[0] and "over_ms=180" in lines[0], lines[0]
