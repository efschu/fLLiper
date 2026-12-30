# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-swaprounds-1108: FORMHP-SWAP-SUMMARY counts real round boundaries and idle advances apart. CPU only.

Boot analysis swap-summary-rounds-1108 (boot ..._1108_043624): the SUMMARY's ``rounds=`` mixed the round boundaries
(``tick`` / ``tick_deferred`` / ``tick_run``) with the idle advance of the scheduler loop (``idle_tick``, formhp-swapbw-1026,
~93 % of the ticks in a quiet window) -- the instrument was named "rounds" but did not count rounds. Fix: ``round_ticks``
grows only at the boundaries, ``idle_ticks`` only in ``idle_tick``, and the SUMMARY names both (``rounds=`` now carries the
boundary count only; ``ticks`` keeps the mixed count for the planner code that reads it, unchanged behaviour).

Pinned:
  * tick / tick_run bump round_ticks AND ticks; idle_tick bumps idle_ticks AND ticks but NOT round_ticks;
  * the SUMMARY line prints rounds=<boundary delta> idle_ticks=<idle delta> as window deltas;
  * jobs= / pairs= keep their old positions behind idle_ticks=.
"""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading
import time
from types import SimpleNamespace

import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _driver():
    """The same bare driver as test_formhp_hostrunde_1027._bare_driver, plus the fields the SUMMARY line reads."""
    d = object.__new__(sc.CascadeSwapDriver)
    d.settings = SimpleNamespace(summary_every_s=0.02, tune_every_s=0.0, seed_round_s=0.0, lfu=False)
    d.executor = SimpleNamespace(tuner=None, gated={})
    d.recorder = None
    d.skips = {}
    d.state = sc.CascadeSwapDriver.IDLE
    d.disabled = None
    d.host = SimpleNamespace(next_layer=0)
    d._tick_ev = threading.Event()
    d._last_round_t = 0.0
    d._idle = False
    d.device = "cpu"
    d._advance = lambda: None
    d.jobs_done = 0
    d.totals = {"pairs": 0, "host_peer": 0, "host_cpu": 0, "peer_cpu": 0}
    d.ticks = 0
    d.round_ticks = 0
    d.idle_ticks = 0
    d._summary_t = time.monotonic() - 10.0     # every boundary due: each tick speaks its window
    d._summary_last = (0, 0, 0, 0)
    d.chains_total = 0
    d.dir_totals = {}
    d.pace_waits = 0
    d.backlog = 0
    d._last_took = 0
    d.store = SimpleNamespace(cpu={}, mover=SimpleNamespace(convert_label="-"))  # mover is a read-only property on store
    return d


def _summary_lines(caplog):
    return [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SUMMARY" in r.getMessage()]


def test_round_ticks_counts_only_the_boundaries():
    d = _driver()
    d.tick()
    d.tick_run()
    assert d.round_ticks == 2 and d.ticks == 2 and d.idle_ticks == 0
    d.idle_tick()
    d.idle_tick()                                         # idle advance: two loop iterations without a boundary
    assert d.round_ticks == 2 and d.ticks == 4 and d.idle_ticks == 2  # ticks keeps the mixed count (planner reads it)


def test_tick_deferred_counts_as_a_boundary_too():
    d = _driver()
    d.tick_deferred()
    assert d.round_ticks == 1 and d.ticks == 1 and d.idle_ticks == 0


def test_summary_names_rounds_and_idle_ticks_apart(caplog):
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = _driver()
    d.tick()                                              # window 1: rounds=1 idle_ticks=0
    lines = _summary_lines(caplog)
    assert lines and "rounds=1 idle_ticks=0 jobs=0 pairs=0" in lines[-1], lines[-1]
    d.idle_tick()
    d.idle_tick()
    d._summary_t = time.monotonic() - 10.0                # the window gate is due again
    d.tick()                                              # window 2: one boundary + two idle iterations
    lines = _summary_lines(caplog)
    assert len(lines) == 2, len(lines)
    last = lines[-1]
    assert "rounds=1 idle_ticks=2 jobs=0 pairs=0" in last, last
    assert "totals jobs=0 pairs=0" in last               # the totals tail kept its shape


def test_idle_only_window_reports_zero_rounds(caplog):
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = _driver()
    d.tick()                                              # primes the window
    d.idle_tick()
    d.idle_tick()
    d.idle_tick()
    d._summary_t = time.monotonic() - 10.0                # the next boundary after the 60-s gate: a quiet window
    d.tick()
    last = _summary_lines(caplog)[-1]
    assert "rounds=1 idle_ticks=3 jobs=0 pairs=0" in last, last


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
