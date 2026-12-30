# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the switch probe starts only at a FULL idle of the scheduler.

experten's hunt v2 on 9daa13d28b: one 290 ms decode round was the probe's one-off pump (~105 ms on the scheduler thread, +420 s after the
executor was built) together with a prefill pass. Now the due probe waits for a full idle (formhp_swap_cascade.note_full_idle writes it on the
driver each scheduler iteration while the probe is still to come: no running decode, no prefill, nothing in flight or waiting); after
FLLIPER_FORMHP_PF2B_SWITCH_PROBE_IDLE_MAX_S (default 1800) without one it starts under load, named as a WARNING. Pinned on the executor's own
integration rig (as test_formhp_pf2b_probe_1121) plus the hook with stand-ins.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging

import pytest

import test_formhp_bufswap_integration_1120 as IT
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_swap_cascade as SC

BX, Rig = IT.BX, IT.Rig


@pytest.fixture(autouse=True)
def _reset():
    IT.ke.set_boot_tokens(None)
    IT.ke.install(None)
    for k in list(BX.STATS):
        BX.STATS[k] = 0.0 if isinstance(BX.STATS[k], float) else (0 if isinstance(BX.STATS[k], int) else BX.STATS[k])
    yield
    IT.ke.install(None)


def _rig(monkeypatch, rows=12):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    for ld in rig.peers.values():                              # the cards' loaders know the raw landing (formhp_bufswap_peer does on the device)
        ld.rings[LN.RING_MARLIN_RAW] = ld.rings[LN.RING_MARLIN]
    rig.settle()
    rig.bx.probe_rows = rows
    rig.bx.probe_block_s = 0.0
    rig.bx.probe_after_s = 0.0
    return rig


def _msgs(caplog, what):
    return [r for r in caplog.records if what in r.getMessage()]


def _until_done(rig, n=200):
    for _ in range(n):
        rig.run(1)
        if rig.bx._probe_done:
            return True
    return False


def test_the_due_probe_waits_while_the_scheduler_is_busy_and_starts_at_its_first_full_idle(monkeypatch, caplog):
    rig = _rig(monkeypatch)
    rig.bx.drv._sched_fully_idle = False                       # a decode / prefill runs, or a request waits
    with caplog.at_level(logging.INFO):
        rig.run(30)
    assert rig.bx._probe is None and not rig.bx._probe_done, "the probe started beside a busy scheduler"
    assert BX.STATS.get("pf2b_probe_deferred", 0) >= 10
    assert len(_msgs(caplog, "SWITCH-PROBE due")) == 1, "the wait is named once"
    assert not _msgs(caplog, "SWITCH-PROBE cold card=")
    assert not getattr(rig.bx.drv, "_probe_settled", False), "the hook must keep reading while the probe is to come"
    rig.bx.drv._sched_fully_idle = True                        # the first full idle
    with caplog.at_level(logging.INFO):
        assert _until_done(rig)
    started = _msgs(caplog, "SWITCH-PROBE started at a full idle of the scheduler")
    assert len(started) == 1 and started[0].levelno == logging.INFO, [r.getMessage() for r in started]
    assert len(_msgs(caplog, "SWITCH-PROBE cold card=")) == 1 and BX.STATS.get("pf2b_probe_under_load", 0) == 0
    rig.run(2)
    assert rig.bx.drv._probe_settled is True, "after the probe the hook stops reading"
    assert rig.violations == [], rig.violations
    rig.finish()


def test_without_a_full_idle_it_starts_under_load_after_the_cap_by_name(monkeypatch, caplog):
    rig = _rig(monkeypatch)
    rig.bx.drv._sched_fully_idle = False
    rig.bx.probe_idle_max_s = 0.0
    with caplog.at_level(logging.INFO):
        assert _until_done(rig)
    warn = _msgs(caplog, "SWITCH-PROBE started UNDER LOAD")
    assert len(warn) == 1 and warn[0].levelno == logging.WARNING, [r.getMessage() for r in warn]
    assert "FLLIPER_FORMHP_PF2B_SWITCH_PROBE_IDLE_MAX_S=0" in warn[0].getMessage()
    assert BX.STATS.get("pf2b_probe_under_load") == 1
    rig.finish()


def test_without_an_idle_reading_the_probe_starts_as_before(monkeypatch, caplog):
    rig = _rig(monkeypatch)                                    # no scheduler hook (a rig): the first quiet boundary, as before
    assert getattr(rig.bx.drv, "_sched_fully_idle", None) is None
    with caplog.at_level(logging.INFO):
        assert _until_done(rig)
    assert len(_msgs(caplog, "SWITCH-PROBE started (no idle reading of the scheduler")) == 1
    rig.finish()


def test_the_default_cap_is_half_an_hour(monkeypatch):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    assert rig.bx.probe_idle_max_s == 1800.0 and rig.bx.probe_after_s == 420.0 and rig.bx.probe_rows == 480   # ON
    rig.settle()
    rig.finish()


class _Sched:
    def __init__(self, idle):
        self.idle, self.calls = idle, 0

    def is_fully_idle(self):
        self.calls += 1
        return self.idle


class _Drv:
    pass


def test_the_scheduler_hook_reads_the_full_idle_only_while_the_probe_is_to_come():
    d, s = _Drv(), _Sched(True)
    SC.note_full_idle(d, s, running=False)
    assert d._sched_fully_idle is True and s.calls == 1
    SC.note_full_idle(d, s, running=True)                      # a running batch / a forward in flight: busy, no scheduler read
    assert d._sched_fully_idle is False and s.calls == 1
    s.idle = False                                             # no running batch, but a request waits (or a chunked prefill)
    SC.note_full_idle(d, s, running=False)
    assert d._sched_fully_idle is False and s.calls == 2
    d._probe_settled, d._sched_fully_idle = True, "untouched"
    SC.note_full_idle(d, s, running=False)
    assert d._sched_fully_idle == "untouched" and s.calls == 2, "a settled probe costs the scheduler loop nothing"


def test_scheduler_idle_tick_notes_the_idle_before_it_drives_the_cascade():
    src = open(SC.__file__).read()
    body = src[src.index("def scheduler_idle_tick("):]
    body = body[: body.index("\ndef ", 10)]
    i_run = body.index("running = True")                       # the in-flight forward counts as running
    i_note = body.index("note_full_idle(d, sched, running)")
    assert i_run < i_note < body.index("_cw.step(") and i_note < body.index("d.idle_tick(running=running)")
