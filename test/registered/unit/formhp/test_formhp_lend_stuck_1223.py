# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only): the two device pictures in which the lent levels did not come back before a prompt, replayed on the REAL lend.
nacht26: experts in lent rows without a way back; nacht27: a switch sent into the idle, acked only with the next round, the pass needed 3 863 MiB beside
3 132 lent and ended out of memory. Wanted: such levels do not count for the pass's width, and a pass that cannot run without them waits and wakes the cards."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_k48_lend_ledger_net_1222 as T
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_control  # noqa: F401 -- loaded in a server long before; its first import would eat the wait below

lend = T.lend
ALL = 32 * T.LEVEL * T.MIB


class _Ctl:
    """The cards ack only after ``need`` wakes (None = never)."""

    def __init__(self, drv, need):
        self.drv, self.need, self.wakes = drv, need, []
        self.layout = types.SimpleNamespace(max_cells=1024)

    def _wake_idle_peers(self, ahead=0):
        self.wakes.append(ahead)
        if self.need is not None and len(self.wakes) >= self.need:
            self.drv.job, self.drv.state = None, "idle"


def _drv(age, need=None):
    d = T._Drv(busy=True)
    d.job.t_plan = time.monotonic() - age
    d.control = _Ctl(d, need)
    return d


def _two_above_the_cut(z):
    z.note_moves([(0, 100 + i, 1, 200 + i, 0, 10 + 30 + i) for i in range(2)])


def test_levels_behind_a_switch_nobody_answers_do_not_count_for_the_width(lend, monkeypatch):
    """MUTANT (nacht27): the decision counted them, the pass was built 3 863 MiB wide."""
    monkeypatch.setattr(LR, "_exchange_driver", lambda: None)
    assert CF._lend_returnable() == ALL
    monkeypatch.setattr(LR, "_exchange_driver", lambda: _drv(0.02))
    assert CF._lend_returnable() == ALL                               # a switch of this moment: done long before the pass launches
    monkeypatch.setattr(LR, "_exchange_driver", lambda: _drv(2.8))
    assert CF._lend_returnable() == 0 and lend.stats["stuck_not_counted"] == 1


def test_levels_under_experts_without_a_way_back_do_not_count(lend, monkeypatch):
    """nacht26: RAM experts written over the standby rows."""
    monkeypatch.setattr(LR, "_exchange_driver", lambda: None)
    _two_above_the_cut(lend)
    assert CF._lend_returnable() == ALL
    lend.note_moves([(0, 7, 2, 1, 1, 200)])                           # expert 7 lands on the row expert 100 would return to
    assert CF._lend_returnable() == 0


def test_a_pass_that_cannot_run_without_the_levels_waits_and_wakes_the_cards(lend, monkeypatch, caplog):
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 5.0)
    monkeypatch.setattr(LR, "now_bound_on", lambda: False)
    _two_above_the_cut(lend)
    d = _drv(0.0, need=4)
    d.bufswap_flip = lambda mv: (lend.note_moves([tuple(m) for m in mv]), True)[1]        # the switch back goes through at once
    with caplog.at_level(logging.WARNING, logger=LR.logger.name):
        assert LR.before_prefill(d, wait_s=0.02, need_mib=20.0) == "back_done"
    assert d.control.wakes[:4] == [0, 1, 0, 1] and lend.lent_levels() == 22               # both parities in turn; the levels came back
    assert "the wait goes on" in caplog.text and "DEFECT" not in caplog.text


def test_the_long_wait_ends_too_and_a_pass_that_fits_does_not_wait_longer(lend, monkeypatch, caplog):
    monkeypatch.setattr(LR, "now_bound_on", lambda: False)
    monkeypatch.setattr(LR, "BACK_WAIT_MAX_S", 0.3)
    _two_above_the_cut(lend)
    for free, least, most in ((5.0, 0.3, 2.0), (500.0, 0.02, 0.25)):
        monkeypatch.setattr(LR, "driver_free_mib", lambda f=free: f)
        t0 = time.perf_counter()
        with caplog.at_level(logging.WARNING, logger=LR.logger.name):
            assert LR.before_prefill(_drv(0.0), wait_s=0.02, need_mib=20.0) == "busy"
        assert least <= time.perf_counter() - t0 < most
    assert caplog.text.count("GIVE-BACK DEFECT not launched") == 2


def test_the_repeated_wake_takes_the_other_parity():
    from flliper.srt.layers.moe import formhp_control as FC
    from flliper.srt.layers.moe import formhp_peer_memop as PM

    asked = []
    ex = types.SimpleNamespace(geometry=types.SimpleNamespace(max_uses_per_window=64, peers=[], peer_req_arrive_flag=lambda i: i), _use=lambda r, a, b: asked.append(r) or r * 64)
    c = types.SimpleNamespace(round_fn=lambda: 41, ex=ex, peer_wakes=0)
    old, PM.peerwait_memop_switch = PM.peerwait_memop_switch, lambda: True
    try:
        FC.HostControl._wake_idle_peers(c)
        FC.HostControl._wake_idle_peers(c, 1)
    finally:
        PM.peerwait_memop_switch = old
    assert asked == [41, 42]
