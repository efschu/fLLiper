# SPDX-License-Identifier: Apache-2.0
"""v100-direkt-qwen-1228: a moves job of the swap engine that is tied to answers on the lane board (formhp_swap_engine.h, FormhpSwapLine): it begins when another card has answered, and says itself when it is through, by a
thread of the engine's. The CPU build with its real threads; nobody here asks the engine unless the test says so."""
import ctypes as C
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
CPU, KEY = torch.device("cpu"), ("cpu", -1)


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    assert KEY in se._ENGINES, se._FAILED
    yield
    se.reset_for_tests()


@pytest.fixture
def board():
    return LN.LaneBoard(np.zeros(LN.bytes_needed(3, 4) // 8, np.int64), 3, 4, create=True, own=True)


def _cmd(board, seat):
    return board.post(seat, [(0, 0, 0, 0, 0, 0, 0)])[0]


def _job(src, dst, **tie):
    """``src`` to ``dst`` as one move of one field."""
    n = int(src.numel())
    f, m = se.fields_array(1), se.moves_array(1)
    f["src_base"], f["dst_base"], f["per"], f["src_stride"], f["dst_stride"], f["src_slots"], f["dst_slots"] = int(src.data_ptr()), int(dst.data_ptr()), n, n, n, 1, 1
    return se.submit_moves_async(CPU, src, f, m, what="tie", **tie)


def _pair(n=4096, seed=0):
    return torch.randint(1, 256, (n,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)), torch.zeros(n, dtype=torch.uint8)


def _until(what, s=10.0):
    t0 = time.monotonic()
    while not what():
        if time.monotonic() - t0 > s:
            return False
        time.sleep(0.0005)
    return True


def test_it_begins_when_every_line_is_answered_and_nobody_asks_it(board):
    src, dst = _pair()
    a, b = _cmd(board, 0), _cmd(board, 1)
    hd = _job(src, dst, after=[board.line(0, a), board.line(1, b)])
    board.answer(0, a, LN.DONE)
    time.sleep(0.05)
    assert se.async_done(hd) is None and not dst.any(), "MUTANT (one answer is enough): the other card has not laid its expert down yet"
    board.answer(1, b, LN.FAIL, LN.AUX_COPY)
    assert _until(lambda: torch.equal(src, dst)), "MUTANT (it waits for DONE): a card that failed has answered, too, and the caller reads what"
    assert se.async_done(hd) is True and se.async_info(hd)["bytes"] == 4096
    se.async_release(hd)


def test_it_says_that_it_is_through_when_the_bytes_are_there(board):
    """MUTANT (the word goes out with the hand-over): the card that waits for it reads what lay there before."""
    n = 1 << 20
    for i in range(60):
        src, dst = _pair(n, seed=i)
        q = _cmd(board, board.own_seat)
        hd = _job(src, dst, tell=board.line(board.own_seat, q))
        while board.said(board.own_seat, q) == LN.PENDING:
            pass
        assert board.said(board.own_seat, q) == LN.DONE and torch.equal(src, dst), i
        assert se.async_done(hd) is True and board.status(board.own_seat, q) == (LN.DONE, 0)
        se.async_release(hd)


def test_one_that_waits_holds_nobody_up_and_two_that_are_tied_run_one_after_the_other(board):
    (a, b), (x, y), z = _pair(seed=1), _pair(seed=2), torch.zeros(4096, dtype=torch.uint8)
    q = _cmd(board, 0)
    first = _job(a, b, after=[board.line(0, q)], tell=board.line(board.own_seat, _cmd(board, board.own_seat)))
    then = _job(b, z, after=[board.line(board.own_seat, 1)])
    assert _until(lambda: se.async_done(_job(x, y)) is True or torch.equal(x, y)) and not b.any() and not z.any(), "a job of nobody's goes past them"
    board.answer(0, q, LN.DONE)
    assert _until(lambda: se.async_done(then) is True) and torch.equal(z, a) and se.async_done(first) is True


def test_what_does_not_come_in_time_is_waited_for_no_longer_and_is_no_fault_of_the_engines(board):
    src, dst = _pair()
    a, q = _cmd(board, 0), _cmd(board, board.own_seat)
    broken = se.stats["broken_jobs"]
    hd = _job(src, dst, after=[board.line(0, a)], tell=board.line(board.own_seat, q), wait_s=0.05)
    assert _until(lambda: se.async_done(hd) is not None) and se.async_done(hd) is False and se.async_wait(hd) is False
    board.answer(0, a, LN.DONE)                                # too late
    time.sleep(0.02)
    assert not dst.any() and _until(lambda: board.said(board.own_seat, q) == LN.FAIL), "who waits for him hears that he does not come"
    assert se.stats["broken_jobs"] == broken and not se._COOL and _until(lambda c=_job(src, dst): se.async_done(c) is True), "MUTANT (counted as a failed job): the engine pauses 256 calls"


def test_called_back_it_never_begins(board):
    src, dst = _pair()
    a, q = _cmd(board, 0), _cmd(board, board.own_seat)
    hd = _job(src, dst, after=[board.line(0, a)], tell=board.line(board.own_seat, q))
    assert se.async_done(hd) is None and se.async_call_back(hd) is True and se.async_done(hd) is False and board.said(board.own_seat, q) == LN.FAIL
    t0 = time.monotonic()
    assert se.async_wait(hd) is False and time.monotonic() - t0 < 1.0, "there is nothing to wait for"
    board.answer(0, a, LN.DONE)
    time.sleep(0.02)
    assert not dst.any() and se.async_call_back(hd) is False, "MUTANT (it is only marked): the row is written after it was given away"
    se.async_release(hd)
    b = _cmd(board, 1)
    board.answer(1, b, LN.DONE)
    hd = _job(src, dst, after=[board.line(1, b)])
    assert _until(lambda: torch.equal(src, dst)) and se.async_call_back(hd) is False and se.async_wait(hd) is True, "begun: it is through when the wait returns"


def test_called_back_or_begun_never_both(board):
    """The answer and the call come at the same moment, many times: either the bytes are all there behind the wait, or none ever comes."""
    came, gone = 0, 0
    for i in range(300):
        src, dst = _pair(1 << 16, seed=i % 7)
        a = _cmd(board, 0)
        hd = _job(src, dst, after=[board.line(0, a)])
        board.answer(0, a, LN.DONE)
        if i % 3:
            time.sleep(i % 11 * 2e-5)
        back = se.async_call_back(hd)
        assert se.async_wait(hd) is (not back)
        assert torch.equal(src, dst) if not back else not dst.any(), (i, back)
        came, gone = came + (not back), gone + back
        se.async_release(hd)
    assert came and gone, (came, gone)


def test_a_job_that_fails_says_so(board):
    src, dst = _pair()
    q = _cmd(board, board.own_seat)
    se._LIBS["cpu"].formhp_swap_inject_fail(se._ENGINES[KEY], 1, 0)
    hd = _job(src, dst, tell=board.line(board.own_seat, q))
    assert _until(lambda: board.said(board.own_seat, q) == LN.FAIL), "MUTANT (only the good end is told): the card waits five seconds"
    assert se.async_done(hd) is False


def test_a_line_that_is_used_again_was_answered(board):
    """Four lines a seat: the fifth command stands where the first one stood."""
    src, dst = _pair()
    a = _cmd(board, 0)
    at = board.line(0, a)
    for q in [a] + [None] * 4:
        q = q or _cmd(board, 0)
        board.answer(0, q, LN.DONE)
    assert board.line(0, q)[0] == at[0] and q == a + 4
    hd = _job(src, dst, after=[at])
    assert _until(lambda: se.async_done(hd) is True) and torch.equal(src, dst), "MUTANT (the very number): it waits for ever"


def test_one_that_stands_behind_nobody_has_a_lane_of_its_own(board, monkeypatch):
    """MUTANT (the lane of the others): it stands behind the jobs that stand behind the rounds."""
    lib, asked = se._LIBS["cpu"], []
    was = {k: getattr(lib, k) for k in ("formhp_swap_submit_moves", "formhp_swap_submit_moves_tied")}
    for k, at in (("formhp_swap_submit_moves", 2), ("formhp_swap_submit_moves_tied", 6)):
        monkeypatch.setattr(lib, k, lambda *a, k=k, at=at: asked.append((k, a[at], a[at + 1])) or was[k](*a))
    q = _cmd(board, board.own_seat)
    for tie in ({}, {"beside": True}, {"tell": board.line(board.own_seat, q)}, {"tell": board.line(board.own_seat, q), "beside": True}):
        src, dst = _pair()
        hd = _job(src, dst, **tie)
        assert _until(lambda: se.async_done(hd) is True) and torch.equal(src, dst)
        se.async_release(hd)
    assert [a[1:] for a in asked] == [(0, 0), (se.BESIDE, 0), (0, 0), (se.BESIDE, 0)] and [a[0][-4:] for a in asked] == ["oves", "oves", "tied", "tied"]


def test_nobody_else_ever_gets_that_lane():
    """RED before: with as many streams as lanes it was the lane of the first one, he stood behind the rounds after all, and was counted as one who does not."""
    lane = lambda key: se._LIBS["cpu"].formhp_swap_lane(se._ENGINES[KEY], key)  # noqa: E731
    streams = [0x7f0000001000 + 16 * i for i in range(9)]
    his, seen = se.LANES - 1, []
    for s in streams:
        seen.append(lane(s))
        assert lane(se.BESIDE) == his
    assert set(seen) == set(range(his)) and seen == [lane(s) for s in streams] and se.engine_stats()["lanes"] == se.LANES, seen


def test_a_line_that_is_none_is_refused(board):
    src, dst = _pair()
    at, seq = board.line(0, _cmd(board, 0))
    for tie in ({"after": [(0, 1)]}, {"after": [(at + 4, 1)]}, {"after": [(at, 0)]}, {"tell": (at + 1, 1)}, {"tell": (at, -1)}):
        assert _job(src, dst, **tie) is None, tie
    assert not dst.any()
    assert _until(lambda c=_job(src, dst): se.async_done(c) is True), "and the engine goes on"


def test_the_end_of_the_engine_waits_for_nobody(board):
    src, dst = _pair()
    a, q = _cmd(board, 0), _cmd(board, board.own_seat)
    _job(src, dst, after=[board.line(0, a)], tell=board.line(board.own_seat, q), wait_s=600.0)
    t0 = time.monotonic()
    se.reset_for_tests()
    assert time.monotonic() - t0 < 5.0 and board.said(board.own_seat, q) == LN.FAIL and not dst.any()


def test_the_boards_own_seat_is_in_its_header(tmp_path):
    p = str(tmp_path / "lanes")
    host = LN.create_shared(p, 4, 8, own=True)
    card = LN.attach_shared(p, host.n_seats, 8)
    assert host.n_seats == 5 and host.own_seat == card.own_seat == 4 and LN.create_shared(p + "2", 4, 8).own_seat == -1
    q = host.post(4, [(-1, -1, -1, LN.RING_STATION_GIVE, 0, 0, 0)])[0]
    at, seq = host.line(4, q)
    w = (C.c_int64 * 4).from_address(at)
    assert card.said(4, q) == LN.PENDING and list(w) == [0, 0, 0, 0]
    w[1], w[0] = LN.DONE, seq
    assert card.said(4, q) == LN.DONE and host.status(4, q) == (LN.DONE, 0) and host.can_post(4, 8)
