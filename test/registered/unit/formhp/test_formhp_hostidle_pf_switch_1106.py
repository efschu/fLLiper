# SPDX-License-Identifier: Apache-2.0
"""§74 FORMHP-HOSTIDLE: a RUN switch with a prefill pass between the two RUNs (the batch continues) is booked apart (pf_switch_ms / pf_switches /
pf_each_ms), never into idle_ms (230ee minute 6, stamps +12.14 ms against +0.4 ms by the log). Clean switches, pauses, back-pressure
stay in idle_ms; a switch without continuing requests (idle server) is no sample at all."""

from __future__ import annotations

import logging
import time
import types

import pytest

from flliper.srt.speculative import formhp_round_run as rr
from flliper.srt.speculative import formhp_round_run_sched as rs


def test_the_line_keeps_the_pf_switch_out_of_idle_ms(caplog):
    h = rr.HostIdle()
    out = None
    with caplog.at_level(logging.INFO, logger=rr.logger.name):
        for i in range(rr.HostIdle.EVERY):
            h.exact(6, 40.0, 0.5, "rest")
            if i == 10:
                h.exact(6, 40.0, 600.0, "pf_switch")        # a prefill pass between the RUNs: 600 ms
            out = h.round(6, 40.5, None, 0.0, 0.0) or out
    assert out is not None
    assert "pf_switches=1" in out and "pf_each_ms=600.0" in out
    # n counts the pf round too (65 exact samples): idle_ms is the 0.5 ms of the rest rounds only
    n = int(out.split(" n=")[1].split()[0])
    assert f"pf_switch_ms={600.0 / n:.2f}" in out
    assert "idle_ms=0.49" in out or "idle_ms=0.50" in out or "idle_ms=0.51" in out
    assert "idle_probed=64/" in out                           # the pf sample is not a clean idle sample


def test_a_clean_switch_stays_in_idle_ms():
    h = rr.HostIdle()
    line = None
    for i in range(rr.HostIdle.EVERY):
        h.exact(6, 40.0, 30.0 if i == 0 else 0.0, "switch" if i == 0 else "rest")
        line = h.round(6, 40.0, None, 0.0, 0.0) or line
    assert "pf_switches=0" in line and "switches=1" in line and "pf_switch_ms=0.00" in line
    assert "rungap_ms=0.47" in line


def test_rids_common():
    reqs = [types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")]
    b = types.SimpleNamespace(reqs=reqs)
    assert rs._rids_common(frozenset({"b", "z"}), b) is True
    assert rs._rids_common(frozenset({"z"}), b) is False
    assert rs._rids_common(frozenset(), b) is False and rs._rids_common(None, b) is False
    assert rs._rids_common(frozenset({"a"}), object()) is False


def test_the_gap_carries_the_rids_of_the_ended_batch():
    reqs = [types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")]
    drv = types.SimpleNamespace(end_t=(1, 2), rows=2)
    end = types.SimpleNamespace(events=[], why="boundary")
    g = rs._gap_open(types.SimpleNamespace(forward_ct=3), drv, end, 5, types.SimpleNamespace(reqs=reqs))
    assert g["rids"] == frozenset({"a", "b"}) and g["bs"] == 2


torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

ROWS, BLOCK = 2, 8


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_CARDSTAMP", raising=False)
    rr._STAMPS.clear()
    rr._LAST_END["ns"] = None
    yield
    rr._STAMPS.clear()
    rr._LAST_END["ns"] = None


def _first_sample(L, monkeypatch, *, clean, pf, prev_ago_s):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    got = []
    monkeypatch.setattr(rr.HOSTIDLE, "exact", lambda bs, card, idle, kind: got.append((card, idle, kind)))
    ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
    drv_sim = rl.HostSimDriver()
    eng = rl.Engine(drv_sim, ring=8, L=L, spin_timeout_ns=int(10e9))
    out = torch.zeros(ROWS * BLOCK, dtype=torch.int64)
    commit, bonus = torch.ones(ROWS, dtype=torch.int32), torch.zeros(ROWS, dtype=torch.int32)
    nsl = torch.zeros(ROWS, dtype=torch.int64)
    ex = drv_sim.register(lambda: time.sleep(0.002))
    body = [rl.Op(rl.OP_GRAPH, a=ex, name="round")] + ring.ops(out, commit, bonus, nsl, ROWS)
    try:
        d = rr.RunDriver(eng, ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=L, lag=2)
        d.install(0, body)
        if prev_ago_s is not None:
            rr._LAST_END["ns"] = time.monotonic_ns() - int(prev_ago_s * 1e9)   # the previous RUN's last end stamp
        d.switch_clean, d.switch_pf = clean, pf
        assert d.start(0, 10, grant=6)
        d.finish()
    finally:
        eng.close()
        ring.close()
    return got


def test_a_switch_with_a_prefill_between_is_a_pf_switch_sample(L, monkeypatch):
    got = _first_sample(L, monkeypatch, clean=False, pf=True, prev_ago_s=0.2)
    card, idle, kind = got[0]
    assert kind == "pf_switch" and idle is not None and idle >= 150.0
    assert all(k != "pf_switch" for _c, _i, k in got[1:])             # only the RUN's first round


def test_a_clean_switch_is_a_switch_sample(L, monkeypatch):
    got = _first_sample(L, monkeypatch, clean=True, pf=False, prev_ago_s=0.01)
    assert got[0][2] == "switch" and got[0][1] is not None


def test_a_forward_between_without_continuing_requests_is_no_sample(L, monkeypatch):
    got = _first_sample(L, monkeypatch, clean=False, pf=False, prev_ago_s=5.0)   # an idle server in between
    assert got[0][1] is None
