# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109 stage 4 (2): the C++ round gate carries 32 rows (FORMHP_RL_GATE_MAX_ROWS 8 -> 32), the Python mirror and the ABI words agree, the 64 -> 256 row caps of the
door adapter / the lane booking, the V100 seat cap, and the image prebuild lookup. The engine is the real g++ library over the host-simulated stream (the s1 world)."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_plan as PL
from flliper.srt import formhp_rows as FR
from flliper.srt.speculative import formhp_round_loop as rl
from test_formhp_cxxrun_s1_1105 import L, World, _check_equal, _fresh, _skip_python_rounds  # noqa: F401  (fixtures)


def test_the_gate_mirror_and_the_library_agree_on_32_rows(L):
    assert rl.GATE_MAX_ROWS == 32
    import ctypes

    gb = (ctypes.c_uint64 * 8)()
    assert L.formhp_rl_gate_abi(gb, 8) == 8 and tuple(gb) == rl.gate_abi_expected()  # sizeof + offsets of the struct with 32-row arrays


@pytest.mark.parametrize("rows", [9, 16, 32])
def test_more_than_8_rows_run_and_equal_the_python_reference(L, rows):
    last0 = tuple(5 + 3 * r for r in range(rows))
    len0 = tuple(100 + 7 * r for r in range(rows))
    w = World(L, rows=rows, last0=last0, len0=len0)
    try:
        _skip_python_rounds(w, 6)
        w.run.install(0, w.body)
        assert w.run.start(0, 6, grant=8)
        end = w.run.finish()
        assert end.status == "declined" and end.why == "grant" and end.rounds == 8 and end.error is None
        _check_equal(w, 6, 8)
    finally:
        w.close()


def test_the_length_bound_of_a_row_above_the_old_cap_declines_before_the_row_passes_it(L):
    rows = 32
    max_len = [10_000] * rows
    max_len[27] = 330  # row 27 sits above the old 8-row arrays
    w = World(L, rows=rows, last0=tuple(5 + r for r in range(rows)), len0=tuple(100 + r for r in range(rows)), max_len=max_len, reserve=24)
    try:
        _skip_python_rounds(w, 4)
        w.run.install(0, w.body)
        assert w.run.start(0, 4, grant=10_000)
        end = w.run.finish()
        assert end.why == "length" and end.why_row == 27 and end.why_value + 24 > 330
        _check_equal(w, 4, end.rounds)
        assert max(vals[3][27] for _, vals in w.got) <= 330
    finally:
        w.close()


def test_more_rows_than_the_gate_carries_is_a_named_fallback(L):
    with pytest.raises(Exception):
        w = World(L, rows=rl.GATE_MAX_ROWS + 1, last0=tuple(range(33)), len0=tuple(range(100, 133)))
        try:
            w.run.install(0, w.body)
            assert w.run.start(0, 0, grant=2)
        finally:
            w.close()


def test_the_door_adapter_and_the_lane_booking_follow_the_launch_rows(monkeypatch):
    assert FR.DOOR_ADAPTER_MAX_ROWS == 256 and FR.V100_LEGACY_MAX_ROWS == 64

    def args(seats):
        return types.SimpleNamespace(max_running_requests=seats, speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, cuda_graph_bs_decode=None)

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: args(8))
    assert PL.lane_rows_max() == 64  # <= 8 seats: the old booking, nothing changes
    base = PL.pdconc_lane_bytes()
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: args(16))
    assert PL.lane_rows_max() == 128 and (PL.pdconc_lane_bytes() >= base or base == 0)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: args(40))
    assert PL.lane_rows_max() == 256  # the adapter's cap
    assert PL.pdconc_lane_bytes(rows=48) <= PL.pdconc_lane_bytes(rows=64)  # an explicit row count still wins


def test_the_seat_cap_holds_at_8_while_a_v100_is_in_the_world_and_is_named_once(caplog):
    import logging

    from flliper.srt import formhp_seats as FS
    from flliper.srt import formhp_vram_haus as H
    from test_formhp_seats_cap8_1109 import _RealBoss, _runtime

    rt = _runtime(FS_cap=16, boss=_RealBoss(free=30000.0))
    rt.tpb = 8
    sched = types.SimpleNamespace(waiting_queue=list(range(14)), chunked_req=None)
    assert rt.v100_seat_limit() is None  # no V100 registered: no limit
    H.register_v100(3, lambda: (0, 0), 16000.0, "v100a")
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        got = FS.admission_cap(sched, 0)
        job = rt.inflight
        FS.admission_cap(sched, 0)  # (review M3: this call also reads the finished map)
    assert got <= 8 and job is not None and len(job.pairs) == 3  # 14 wanted, 8 asked (3 pairs: ids 4..9): the V100 carries 64 rows
    assert sum(1 for r in caplog.records if "V100-CAP" in r.getMessage()) == 1


def test_the_result_ring_and_the_c_tail_carry_32_requests():
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt import formhp_plan as P

    assert ct.MAX_BS == 32 == rl.GATE_MAX_ROWS  # bs > MAX_BS leaves the C++ round engine for the Python path
    r = ct.ResultRing(block=8, ring=4, backend="mmap")
    try:
        assert r.slot_bytes >= 8 * 32 * 8 + 4 * 32 * 2 + 8 * 32  # tokens + commit/bonus + nsl for 32 rows
    finally:
        r.close()
    assert P.cxxloop_record_pool_mib() == 42  # 8 seats: 24 recorded rounds at the measured price (test_formhp_recordings_book_1224)
