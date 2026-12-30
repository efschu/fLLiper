# SPDX-License-Identifier: Apache-2.0
"""formhp-linkpace-1028: beside the decode the swap staging's pace wait follows the MEASURED PCIe link use. CPU only.

formb169 (1b67d81a2): moves_per_round 0.9-1.2 (~70 MB/s), FORMHP-SWAP-TUNE bw_host_peer_gbps 6.82, deferred up to 1411 --
the staging waited one round boundary per measured window of work while the 5090's TX and the 3080s' links sat nearly idle.
Pinned (stubbed NVML sampler, plain pytest, never -n):
  * repro: a paced stage beside the decode with its link measured free does NOT wait per boundary ("voll schieben");
  * MUTANT GUARD (danger direction: the decode loses its RX / the round its time): a BUSY direction still paces; an
    UNMEASURED one (no sample, stale, counter unsupported, no capacity) keeps the old pace; a stage without a link keeps it;
  * DOWN needs only the 5090's TX; UP needs the 5090's RX and every 3080's TX;
  * FLLIPER_FORMHP_SWAP_LINK_PACE=0 = the old pace; FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC sets the threshold;
  * the stages pass their direction (down / up) through _run_lanes; the FORMHP-SWAP-LINK line names GB/s and counters.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import threading
import time
import types

import pytest

from flliper.srt.layers.moe import formhp_link_pace as lp
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CAP = 31.5  # x16 gen 4, GB/s per direction


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LINK_PACE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_DECODE_PACED", raising=False)
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)


def _sampler(rates, clock=None, caps=None):
    """rates = {card: (tx, rx)} GB/s; a fixed clock so samples are fresh."""
    t = {"now": 100.0}
    s = lp.LinkSampler({c: c for c in rates}, read=lambda h: rates[h],
                       ceiling=lambda h, c: (caps or {}).get(c, CAP), clock=clock or (lambda: t["now"]))
    s.sample_once()
    return s


# formb169-like decode: the 5090 RX busy (peer results), TX nearly idle; the 3080s nearly idle both ways
DECODE = {"host": (0.4, 18.0), "peer1": (0.3, 0.2), "peer2": (0.3, 0.2)}


def _driver(sampler):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._tick_ev = threading.Event()
    d.pace_waits = 0
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=1.0, background=True, stage_idle_s=0.01)
    d._last_round_t = time.monotonic()  # decode rounds run
    d._link_tried, d._link = True, sampler
    return d


def _run(d, link):
    work = []

    def fn(it):
        work.append(it)
        time.sleep(0.003)  # > the 1 ms budget: without the link every unit after the first waits for a boundary

    d._paced([1, 2, 3, 4], fn, urgent=False, link=link)
    assert work == [1, 2, 3, 4]
    return d


# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb169_free_tx_pushes_the_down_stage_without_boundary_waits():
    """RED on the line: _paced has no link and waits per boundary (pace_waits >= 3) while the 5090's TX sits at 0.4 GB/s."""
    d = _run(_driver(_sampler(DECODE)), "down")
    assert d.pace_waits == 0 and d.link_skips >= 3


def test_mutant_guard_busy_rx_still_paces_the_up_stage():
    """UP needs the 5090's RX -- busy in decode (18 of 31.5 GB/s >= 0.5 x cap): the staging must not take it."""
    d = _run(_driver(_sampler(DECODE)), "up")
    assert d.pace_waits >= 3 and d.link_busy >= 3 and getattr(d, "link_skips", 0) == 0


def test_mutant_guard_a_busy_peer_tx_paces_up():
    rates = dict(DECODE, host=(0.4, 1.0), peer2=(20.0, 0.2))
    s = _sampler(rates)
    assert s.free("down") is True and s.free("up") is False
    assert _sampler(dict(rates, peer2=(0.3, 0.2))).free("up") is True


def test_mutant_guard_unmeasured_keeps_the_old_pace():
    d = _run(_driver(None), "down")  # no sampler (no NVML)
    assert d.pace_waits >= 3 and d.link_unmeasured >= 3
    s = _sampler({"host": (None, None)})  # counter unsupported
    assert s.free("down") is None
    s2 = _sampler({"host": (0.1, 0.1)}, caps={"host": None})  # no capacity known
    assert s2.free("down") is None
    clk = {"now": 100.0}
    s3 = _sampler({"host": (0.1, 0.1)}, clock=lambda: clk["now"])
    clk["now"] += lp.STALE_S + 0.1  # the sampler stalled
    assert s3.free("down") is None
    assert s3.free("sideways") is None
    d2 = _run(_driver(_sampler(DECODE)), None)  # a stage without a link: the old pace
    assert d2.pace_waits >= 3


def test_switch_and_threshold(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LINK_PACE", "0")
    assert _run(_driver(_sampler(DECODE)), "down").pace_waits >= 3
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LINK_PACE")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC", "0.01")  # 0.4 GB/s TX >= 0.315: busy
    assert _sampler(DECODE).free("down") is False
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC", "0.8")  # 18 < 25.2: RX free
    assert _sampler(DECODE).free("up") is True


def test_needs_by_direction():
    s = _sampler(DECODE)
    assert s.needs["down"] == (("host", "tx"),)
    assert s.needs["up"] == (("host", "rx"), ("peer1", "tx"), ("peer2", "tx"))


def test_stages_pass_their_direction_through_the_lanes(monkeypatch):
    seen = []
    d = _driver(_sampler(DECODE))
    monkeypatch.setattr(d, "_paced", lambda items, fn, unbounded=False, urgent=False, link=None: seen.append(link))
    monkeypatch.setattr(d, "_lanes_on", lambda job: False)
    job = types.SimpleNamespace(unbounded=False, urgent=False)
    d._run_lanes({"seat0": [lambda: None], "seat1": [lambda: None]}, job, link="up")
    assert seen == ["up"]
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._stage_down) + inspect.getsource(sc.CascadeSwapDriver._stage_up)
    assert 'link="down"' in src and 'link="up"' in src


def test_link_line_names_rates_and_counters(caplog):
    d = _driver(_sampler(DECODE))
    d.ticks, d.totals, d._last_deferred = 40, {"pairs": 30}, 1411
    _run(d, "down")
    with caplog.at_level(logging.INFO):
        d._link_line()
    txt = caplog.text
    assert "FORMHP-SWAP-LINK host tx=0.40 rx=18.00 cap=31.5" in txt and "peer2 tx=0.30" in txt
    assert "skipped_free=3" in txt and "rounds=40 pairs=30 moves_per_round=1.50 deferred=1411" in txt


def test_sampler_thread_samples_and_stops():
    n = {"k": 0}

    def read(h):
        n["k"] += 1
        return (0.1, 0.2)

    s = lp.LinkSampler({"host": 0}, read=read, ceiling=lambda h, c: CAP, period_s=0.02)
    s.start()
    deadline = time.monotonic() + 2.0
    while n["k"] < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    s.stop()
    assert n["k"] >= 3 and s.free("down") is True
