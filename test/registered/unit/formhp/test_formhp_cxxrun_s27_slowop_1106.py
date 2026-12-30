# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §27: the RUN round's slowest issue op. 230dk bs6: 12 RUN rounds with 93-162 ms of engine host time
(p50 1.2 ms), all 3-4 rounds after a pause -- the engine's driver calls are native (no GIL), so a blocked driver call or a host op stalls the
issue; the logs could not say which. The engine now records per round the slowest op outside the card waits (index, kind, ns) in its trace;
a round at or above FLLIPER_FORMHP_CXXRUN_SLOWOP_MS host names it (FORMHP-CXXRUN SLOWOP) and the run line sums them per op name."""

from __future__ import annotations

import ctypes
import logging
import time
import types

import pytest

from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run as rr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(scope="module")
def L():
    return rl.lib()


def test_the_engine_names_the_slowest_issue_op_of_each_round(L):
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=4, L=L, spin_timeout_ns=int(5e9))
    try:
        buf = (ctypes.c_uint64 * 4)()

        @rl.HOST_FN
        def slow(args, user, rnd):
            time.sleep(0.03 if int(rnd) == 2 else 0.0)
            return rl.RL_OK

        p = rl.Program(keep=[slow, buf])
        p.add(rl.Op(rl.OP_MEMSET32, a=ctypes.addressof(buf), b=7, n=2, name="ms"))
        p.add(rl.Op(rl.OP_HOST, a=ctypes.cast(slow, ctypes.c_void_p).value, name="the.slow.host"))
        p.add(rl.Op(rl.OP_MEMSET32, a=ctypes.addressof(buf) + 8, b=9, n=2, name="ms2"))
        eng.set_program(0, p)
        for rnd in (1, 2, 3):
            assert eng.run_command(0, rnd).status == rl.DONE
        tr = {int(t.round): t for t in eng.trace(1)}
        assert tr[2].slow_op == 1 and tr[2].slow_kind == rl.OP_HOST and tr[2].slow_ns >= 25_000_000
        assert tr[1].slow_ns < 25_000_000 and tr[1].slow_op in (0, 1, 2)
    finally:
        eng.close()


def _drv_with(ops):
    d = rr.RunDriver.__new__(rr.RunDriver)
    d.rank = 0
    d.programs = {7: types.SimpleNamespace(ops=[types.SimpleNamespace(name=n) for n in ops])}
    return d


def test_a_slow_round_names_its_op_and_the_run_line_sums_them(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_SLOWOP_MS", raising=False)
    d = _drv_with(["chain.prep.0", "verify.seg3", "tail.copy"])
    t = types.SimpleNamespace(program=7, slow_op=1, slow_kind=rl.OP_GRAPH, slow_ns=110_000_000)
    d._slowop(11143, t, 110.6)
    msg = [m for m in caplog.messages if "SLOWOP" in m]
    assert msg and "round=11143 host_ms=110.6 op=1 kind=graph name=verify.seg3 op_ms=110.0 rest_ms=0.6" in msg[0]
    assert d.slow_ops == {"verify.seg3": [1, pytest.approx(110.0)]}


def test_the_line_rate_is_capped_but_every_round_is_counted(caplog):
    caplog.set_level(logging.INFO)
    d = _drv_with(["a"])
    t = types.SimpleNamespace(program=7, slow_op=0, slow_kind=rl.OP_HOST, slow_ns=30_000_000)
    for i in range(10):
        d._slowop(i, t, 31.0)
    assert sum(1 for m in caplog.messages if "SLOWOP" in m) == rr.SLOWOP_PER_S
    assert d.slow_ops["a"][0] == 10


def test_the_threshold_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_SLOWOP_MS", raising=False)
    rr._SLOWOP_MS.clear()
    assert rr.slowop_ms() == 20.0
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SLOWOP_MS", "0")
    assert rr.slowop_ms() == 20.0               # review s27 L4: read once per process
    rr._SLOWOP_MS.clear()
    assert rr.slowop_ms() == float("inf")
    rr._SLOWOP_MS.clear()


def test_instrument_calls_the_slowop_above_the_threshold():
    import inspect

    src = inspect.getsource(rr.RunDriver._instrument)
    assert "if host >= slowop_ms():" in src and "self._slowop(r, t, host)" in src


def test_a_card_wait_is_never_the_slow_op(L):
    drv = rl.HostSimDriver(delay_s=0.03)                       # the card: every stream item 30 ms
    eng = rl.Engine(drv, ring=4, L=L, spin_timeout_ns=int(5e9))
    try:
        word = (ctypes.c_uint64 * 1)()
        p = rl.Program(keep=[word])
        p.add(rl.Op(rl.OP_WRITE64, a=ctypes.addressof(word), b=0, flags=rl.F_ROUND_VALUE, name="publish"))
        p.add(rl.Op(rl.OP_SPIN64, a=ctypes.addressof(word), b=0, flags=rl.F_ROUND_VALUE, name="wait.card"))
        eng.set_program(0, p)
        assert eng.run_command(0, 5).status == rl.DONE
        t = [x for x in eng.trace(5) if int(x.round) == 5][0]
        assert int(t.spin_ns) >= 20_000_000                     # the round did wait for the card
        assert t.slow_op == 0 and t.slow_ns < 10_000_000         # the slowest ISSUE op is the publish, not the wait
    finally:
        eng.close()



def test_a_declined_round_is_traced_with_its_slow_gate(L):
    """review s27 M1: a gate that stalls and then declines -- its round ends the command and still lands in the trace ring."""
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=4, L=L, spin_timeout_ns=int(5e9))
    try:
        @rl.HOST_FN
        def gate(args, user, rnd):
            time.sleep(0.03)
            return rl.RL_DECLINE

        p = rl.Program(keep=[gate])
        p.add(rl.Op(rl.OP_GATE, a=ctypes.cast(gate, ctypes.c_void_p).value, name="slow.gate"))
        eng.set_program(0, p)
        r = eng.run_command(0, 9)
        assert r.status == rl.DECLINED
        t = [x for x in eng.trace(9) if int(x.round) == 9]
        assert t and t[0].slow_op == 0 and t[0].slow_kind == rl.OP_GATE and t[0].slow_ns >= 25_000_000 and int(t[0].wall_ns) >= 25_000_000
    finally:
        eng.close()


def test_a_declined_run_end_names_its_slow_round(caplog):
    caplog.set_level(logging.INFO)
    rr._SLOWOP_MS.clear()
    d = _drv_with(["slow.gate"])
    tr = types.SimpleNamespace(round=77, wall_ns=40_000_000, spin_ns=0, program=7, slow_op=0, slow_kind=rl.OP_GATE, slow_ns=39_000_000)
    d.engine = types.SimpleNamespace(trace=lambda r, n: [tr])
    d._end_slowop(77)
    assert any("SLOWOP" in m and "round=77" in m and "kind=gate name=slow.gate" in m for m in caplog.messages)
    rr._SLOWOP_MS.clear()


def test_no_slow_op_is_no_kind(caplog):
    caplog.set_level(logging.INFO)
    d = _drv_with(["a"])
    t = types.SimpleNamespace(program=7, slow_op=-1, slow_kind=0, slow_ns=0)
    d._slowop(1, t, 25.0)
    assert d.slow_ops == {"-": [1, 0.0]}
    assert any("op=-1 kind=- name=-" in m for m in caplog.messages)   # review s27 L5: never "kind=nop" for no op


def test_the_run_end_reads_the_declined_or_failed_round():
    import inspect

    src = inspect.getsource(rr.RunDriver._end)
    assert "if int(res.status) in (rl.DECLINED, rl.ERROR):" in src and "self._end_slowop(F + issued)" in src
