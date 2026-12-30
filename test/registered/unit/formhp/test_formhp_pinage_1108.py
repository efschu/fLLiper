# SPDX-License-Identifier: Apache-2.0
"""The age of the OLDEST STILL OPEN evict-tail pin on the #1465 line
(``pin_open_oldest_ms``) plus one WARN per incident when it passes FLLIPER_FORMHP_PIN_STUCK_S (Vorgabe 30 s). CPU only, plain
pytest, never -n.

Befund: ``pin_age_ms_p50/p90/max`` is measured at the ACK only (``_drain_pin_released`` out of ``_s108_ack``) -- a pin whose op is
never acked shows up there NEVER, so a stuck pin was invisible. The new field rides the #1465 WRITE-BACK DRAIN line of the pinned
evict tail (measured where the tail walks the pins anyway), the WARN names it once per ack id; a new incident is possible only
after that id's ack. MELDEND ONLY: no behaviour change, no pin release, no timer, no thread; gate stays FLLIPER_FORMHP_DRAIN_GPU_WAIT
(switch 0 -> the tail does not run, nothing is measured, nothing warns).

Cases: A one open pin over the threshold -> pin_open_oldest_ms > 30000 and exactly one WARN (later tails stay quiet); B after the
ack no further WARN, a new pin of the same id may name a new incident; C no open pins -> the field is ``-``; D switch 0 -> neither
the field nor a WARN appears. Clock per monkeypatch of the module's ``time`` (a frozen counter advanced between the tails), never
by sleeping.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_detach as fd  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc_mod  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_drainwait_1108 import _ack_stub, _ev_params, _evict_tree, _Ev, _issue, _tree  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PIN_STUCK_S", raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "0")
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    monkeypatch.setattr(URC, "_drain_gw_said", None, raising=False)
    monkeypatch.setattr(URC, "_drain_gw_stats", None, raising=False)
    monkeypatch.setattr(URC, "_join_on_said", True, raising=False)
    yield


def _clock(start: float = 1000.0):
    """A frozen ``perf_counter`` (constant during one tail, advanced BETWEEN the tails by the test). A pin stamped in tail N and
    measured in tail N+1 is exactly as old as the advance -- no sleeps, no timing races."""
    box = {"t": start}

    def perf_counter():
        return box["t"]

    return types.SimpleNamespace(perf_counter=perf_counter), box


def _warns(caplog):
    return [r.getMessage() for r in caplog.records if "PIN-STUCK" in r.getMessage()]


def _drain_line(caplog):
    return [r.getMessage() for r in caplog.records if "#1465 WRITE-BACK DRAIN" in r.getMessage()][-1]


def _oldest(line):
    return line.split("pin_open_oldest_ms=")[1].split()[0]


# ------------------------------------------------------------------------------------------------ A: an old open pin is named once
def test_old_open_pin_shows_age_and_warns_exactly_once(monkeypatch, caplog):
    clock, box = _clock()
    monkeypatch.setattr(urc_mod, "time", clock)
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)                      # tail 1: the open op gets pinned, age 0 at this instant
    box["t"] += 31.0                               # the ack never came: 31 s pass between the tails
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)                  # tail 2: the pin is STILL open -- field + WARN
        line = _drain_line(caplog)
        assert int(_oldest(line)) > 30000, line
        w = _warns(caplog)
        assert len(w) == 1, w
        assert "ack=7" in w[0] and "age_ms=31000" in w[0] and "open_pins=1" in w[0] and "node=7" in w[0], w[0]
        URC._evict_tail_pinned(t)                  # tail 3: same id, still open -> still exactly one WARN
        assert len(_warns(caplog)) == 1


# ------------------------------------------------------------------------------------------------ B: one incident per ack, a new one after the ack
def test_warn_once_per_ack_id_new_incident_after_the_ack(monkeypatch, caplog):
    clock, box = _clock()
    monkeypatch.setattr(urc_mod, "time", clock)
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    box["t"] += 31.0
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)                  # incident 1 named
        assert len(_warns(caplog)) == 1
        ev.land()
        t.writing_check()                          # the ordinary poll acks -- the incident is closed
        assert len(_warns(caplog)) == 1 and t.acked == [7] and 7 not in t._drain_deferred_acks
        box["t"] += 31.0
        _issue(t, 7, _Ev(), locked=False)          # the same ack id, pinned anew
        URC._evict_tail_pinned(t)                  # pins at this instant: age 0, no WARN yet
        assert len(_warns(caplog)) == 1
        box["t"] += 31.0
        URC._evict_tail_pinned(t)                  # the new incident may name itself again
        assert len(_warns(caplog)) == 2


# ------------------------------------------------------------------------------------------------ C: nothing open -> "-"
def test_no_open_pin_the_field_is_a_dash_and_no_warn(monkeypatch, caplog):
    t = _tree([(7, _Ev(done=True), False)])        # landed: acked inside the tail, nothing stays open
    _ack_stub(t)
    clock, box = _clock()
    monkeypatch.setattr(urc_mod, "time", clock)
    box["t"] += 31.0
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)
        line = _drain_line(caplog)
        assert "pin_open_oldest_ms=-" in line, line
        assert _warns(caplog) == []


# ------------------------------------------------------------------------------------------------ D: switch 0 -> nothing
def test_switch_0_writes_the_old_line_without_field_and_never_warns(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", "0")
    t = _evict_tree(monkeypatch)                   # the walk holds node 10 with an OPEN save -- the stuck case of the field
    _issue(t, 7, _Ev(), locked=False)
    with caplog.at_level(logging.INFO):
        URC.evict(t, _ev_params())                 # switch 0: writing_check(write_back=True), not the pinned tail
    msgs = [r.getMessage() for r in caplog.records]
    assert any("#1465 WRITE-BACK DRAIN" in m and "own=all" in m for m in msgs), msgs
    assert not any("pin_open_oldest_ms" in m for m in msgs)
    assert not any("PIN-STUCK" in m for m in msgs)


# ------------------------------------------------------------------------------------------------ the threshold is the env var
def test_threshold_reads_the_env_with_the_vorgabe_30(monkeypatch, caplog):
    clock, box = _clock()
    monkeypatch.setattr(urc_mod, "time", clock)
    t = _tree([(7, _Ev(), False)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    monkeypatch.setenv("FLLIPER_FORMHP_PIN_STUCK_S", "10")
    box["t"] += 11.0                               # older than 10 s, younger than the Vorgabe 30 s
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)
        assert len(_warns(caplog)) == 1            # the lowered threshold names it
        assert "threshold_s=10" in _warns(caplog)[0]
    monkeypatch.delenv("FLLIPER_FORMHP_PIN_STUCK_S", raising=False)
    box["t"] += 20.0                               # age now 31 s of an old pin -- still the same incident, one WARN holds
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)
        assert len(_warns(caplog)) == 1
