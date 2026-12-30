# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108b (5) lbw-rope-bound: the Wirkungszeile of the silent Default-AN feature.

The feature itself (the reservation as the RoPE bound, formhp-h2-1105) is untouched; pinned here is ONLY the counting and the
line (CPU only, no CUDA). Every close goes through the real FEATURE-EFFECT close (its collectors run inline, no side thread in
tests) -- no test calls the collector by hand (review B-T):

  * the counters grow with every intervention and the window's line carries them;
  * the collector is armed at MODULE IMPORT (review B-3: not from the round glue) -- a process whose rounds never pass the glue
    still closes ONE line, ``verdict=idle`` with "since process start" (FINDING label, not the graded NO_EFFECT, review B-1);
  * the boot marker is booked once per process: a second window without rounds closes NO line (review B-2);
  * the round path does no FEATURE-EFFECT work at all, switch on or off (review B-5: no env read, no register, no lock);
  * switch ``FLLIPER_FORMHP_LAUNCH_BEFORE_WAIT=0``: the old path, the line reads ``inactive`` with the switch.
"""
from __future__ import annotations

import importlib
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.speculative import formhp_lbw as lbw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(lbw.ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    fe.reset_for_tests()
    lbw.reset_for_tests()          # a fresh process: armed like the import
    yield
    fe.reset_for_tests()
    lbw.reset_for_tests()


class _W:
    def __init__(self, *flags):
        self.spec_v2_attn_backends = tuple(types.SimpleNamespace(needs_cpu_seq_lens=f) for f in flags)


_CLOSE_N = [0]


def _close() -> str:
    """One due FEATURE-EFFECT close through ``fe.tick`` (its collectors run inline -- what the side thread does before a close)."""
    _CLOSE_N[0] += 1
    fe.tick()                                   # sets the window clock when unset
    return "\n".join(fe.tick(now=fe._clock() + 10000.0 * _CLOSE_N[0]))


def _lbw_line(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if "name=lbw-rope-bound" in ln)


def _spec():
    return types.SimpleNamespace()


# -------------------------------------------------------------------------------------------- the counters of the interventions
def test_counters_grow_with_every_intervention_and_the_line_carries_them():
    s = _spec()
    assert lbw.set_bound(s, [7]) is True and getattr(s, lbw.ATTR, None) == [7]
    lbw.note_rope_bound()
    lbw.note_rope_bound()
    lbw.drop_bound(s)                 # membership changed: the bound drops (counted)
    lbw.note_rope_device_read()       # one sync stayed for the next round
    lbw.maybe_verdict(_W(False), None)
    line = _lbw_line(_close())
    assert "FEATURE-EFFECT name=lbw-rope-bound" in line
    assert "rounds=1 bound=1 rope_bound=2 rope_device_reads=1 dropped=1" in line
    assert "p90=1.00" in line and "n=1" in line      # one reads-per-round sample of the stretch: 1 read / 1 round
    assert "verdict=IMPL_GAP" in line                # one device read stayed, against target 0


def test_no_device_read_at_all_grades_ok():
    lbw.set_bound(_spec(), [3])
    lbw.note_rope_bound()
    lbw.maybe_verdict(_W(False), None)
    line = _lbw_line(_close())
    assert "rope_bound=1 rope_device_reads=0" in line and "verdict=OK" in line


def test_second_window_books_only_the_new_delta():
    lbw.maybe_verdict(_W(False), None)
    assert "rounds=1 bound=0 rope_bound=0 rope_device_reads=0 dropped=0" in _lbw_line(_close())
    lbw.maybe_verdict(_W(False), None)    # the next window holds only the new round
    assert "rounds=1 bound=0 rope_bound=0 rope_device_reads=0 dropped=0" in _lbw_line(_close())


# -------------------------------------------------------------------------------------------- arm at import, once per boot
def test_import_arms_and_a_glue_free_process_closes_one_idle_line():
    """Mb1 analogue: the module import is the arm point. A fresh FEATURE-EFFECT state (no collectors) and a module (re)import
    -- no round ever reaches ``maybe_verdict`` -- must close one line; without the import's arm there is none (red)."""
    fe.reset_for_tests()                         # no collector left
    importlib.reload(lbw)                        # what the EAGLE v2 worker's import does
    line = _lbw_line(_close())
    assert "FEATURE-EFFECT name=lbw-rope-bound" in line, line
    assert "verdict=idle" in line and "since_process_start" in line and "rounds_since_start=0" in line
    assert "verdict=NO_EFFECT" not in line and "in_this_boot_profile" not in line   # B-1 / B-3: no graded code, no claimed scope
    assert _lbw_line(_close()) == ""             # B-2: the boot marker is spent -- an idle window closes no further line


def test_idle_window_after_rounds_names_the_window_not_the_boot():
    lbw.maybe_verdict(_W(False), None)
    assert "verdict=OK" in _lbw_line(_close())   # first window: one round (and the boot marker)
    assert _lbw_line(_close()) == ""             # nothing since: silent, not one line per 60 s


def test_round_path_does_no_feature_effect_work(monkeypatch):
    """B-5: ``maybe_verdict`` runs per decode round -- no env read of the effect switch, no register (blocking lock), no booking,
    no re-arm; with the switch ON and OFF alike."""
    calls = []
    for name in ("on", "register", "observe", "count", "add_collector", "tick"):
        monkeypatch.setattr(fe, name, lambda *a, _n=name, **k: calls.append(_n))
    for sw in ("1", "0"):
        monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", sw)
        for _ in range(50):
            lbw.maybe_verdict(_W(False), None)
    assert calls == [], calls
    assert lbw.stats()["rounds"] == 100


def test_switch_off_behaves_like_before_and_reads_inactive(caplog, monkeypatch):
    monkeypatch.setenv(lbw.ENV, "0")
    lbw.reset_for_tests()             # the switch is read once per process
    s = _spec()
    assert lbw.set_bound(s, [7]) is False and getattr(s, lbw.ATTR, None) is None
    assert lbw.enabled() is False
    with caplog.at_level(logging.INFO):
        lbw.maybe_verdict(_W(False), None)
        lbw.maybe_verdict(_W(False), None)
    marks = [r.getMessage() for r in caplog.records if lbw.MARK in r.getMessage()]
    assert len(marks) == 1 and "(FLLIPER_FORMHP_LAUNCH_BEFORE_WAIT=0)" in marks[0]
    assert lbw.stats()["rounds"] == 2     # the truth test still runs once, the old path stays
    lbw.note_rope_device_read()
    line = _lbw_line(_close())
    assert "verdict=inactive" in line and "FLLIPER_FORMHP_LAUNCH_BEFORE_WAIT=0" in line and "IMPL_GAP" not in line
