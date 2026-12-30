# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §31: the RUN round gap split by cause. GPU test 2 (230dn): 18 body ops issue in 0.035 ms, an op costs 0.7-3 us --
the production gap (ROUNDGAP tag=run p50 0.77 / p90 1.33 ms, engine host 0.4-1.2 ms) is NOT the driver calls' price. The engine now sums
its issue time per op kind per round (trace ``kind_us``); FORMHP-CXXRUN GAPSPLIT names host per kind, the host no op covers (the loop,
preemption) and the inter-round time."""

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


def test_the_engine_sums_issue_time_per_op_kind(L):
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=4, L=L, spin_timeout_ns=int(5e9))
    try:
        buf = (ctypes.c_uint64 * 4)()

        @rl.HOST_FN
        def slow(args, user, rnd):
            time.sleep(0.004)
            return rl.RL_OK

        p = rl.Program(keep=[slow, buf])
        p.add(rl.Op(rl.OP_HOST, a=ctypes.cast(slow, ctypes.c_void_p).value, name="h1"))
        p.add(rl.Op(rl.OP_MEMSET32, a=ctypes.addressof(buf), b=7, n=2, name="ms"))
        p.add(rl.Op(rl.OP_HOST, a=ctypes.cast(slow, ctypes.c_void_p).value, name="h2"))
        eng.set_program(0, p)
        assert eng.run_command(0, 3).status == rl.DONE
        t = [x for x in eng.trace(3) if int(x.round) == 3][0]
        assert int(t.kind_us[rl.OP_HOST]) >= 7000            # two 4 ms host steps summed
        assert int(t.kind_us[rl.OP_MEMSET32]) < 2000 and int(t.kind_us[rl.OP_GRAPH]) == 0
    finally:
        eng.close()


def _drv():
    d = rr.RunDriver.__new__(rr.RunDriver)
    d.rank = 0
    return d


def _t(**kind):
    ku = (ctypes.c_uint32 * 16)()
    for k, v in kind.items():
        ku[getattr(rl, "OP_" + k.upper())] = v
    return types.SimpleNamespace(kind_us=ku)


def test_the_gapsplit_line_names_kinds_uncovered_and_inter(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rr, "GAPSPLIT_EVERY", 4)
    d = _drv()
    for _ in range(4):
        d._gapsplit(_t(graph=300, host=100, d2d=20), host_ms=0.6, inter_ms=0.15, spin_ms=20.0)
    ln = [m for m in caplog.messages if "GAPSPLIT" in m]
    assert ln and "n=4 host_ms=0.600/0.600 inter_ms=0.150/0.150 spin_ms=20.00/20.00 uncovered_ms=0.180/0.180" in ln[0]
    assert "by_kind_ms=graph:0.300/0.300,host:0.100/0.100,d2d:0.020/0.020" in ln[0]


def test_a_paused_rounds_wait_is_no_host_issue_time(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rr, "GAPSPLIT_EVERY", 1)
    d = _drv()
    d._gapsplit(_t(host=45_100, graph=300), host_ms=0.4, inter_ms=0.1, spin_ms=0.0, paused_ms=45.0)
    ln = [m for m in caplog.messages if "GAPSPLIT" in m][0]
    assert "host:0.100/0.100" in ln and "uncovered_ms=0.000/0.000" in ln


def test_instrument_feeds_the_gapsplit():
    import inspect

    src = inspect.getsource(rr.RunDriver._instrument)
    assert "self._gapsplit(t, host, inter, spin, paused_ms)" in src and "paused_ms = dt" in src
