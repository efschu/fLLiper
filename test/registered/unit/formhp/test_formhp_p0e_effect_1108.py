# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108b (6) p0e_lb_budget: the Wirkungszeile of the silent Default-AN feature.

The feature itself (closed scheduler-thread budget per load-back room eviction, Paket 0e) is untouched -- its full behavior
tests stay in test/registered/unit/mem_cache/test_p0e_lb_evict_budget_1103.py. Pinned here (CPU only): the FEED of the
existing FEATURE-EFFECT name=p0e_lb_budget, through the real FEATURE-EFFECT close (collectors inline, no side thread in tests;
no test calls the collector by hand, review B-T):

  * the counters grow with every intervention (refusals, skipped drains) and the closing window's line carries those numbers;
  * each window books only its NEW deltas; a window without activity after the boot's first closes NO line (review B-2);
  * the module import arms the collector (the cache component imports it before the first load-back): one boot line also when
    the budget path never runs (Mb4 analogue);
  * the boot line grades nothing (review B-1/B-3): ``inactive`` when the boot form rules the budget out (switch 0 / not the
    Form B solo host), ``idle`` (window scope) otherwise, ``unknown`` form named as such (review B-6);
  * Schalter 0 behaves like before: walk_begin returns None (the old path), no budget book touched; defaults stay AN.
"""
from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import lb_evict_budget as lbb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(lbb.ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    fe.reset_for_tests()
    lbb.reset_for_tests()                      # a fresh process: armed like the import
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()


_CLOSE_N = [0]


def _close() -> str:
    """One due FEATURE-EFFECT close through ``fe.tick`` (its collectors run inline); returns this feature's line(s)."""
    _CLOSE_N[0] += 1
    fe.tick()
    out = fe.tick(now=fe._clock() + 10000.0 * _CLOSE_N[0])
    return "\n".join(ln for ln in out if "name=p0e_lb_budget" in ln)


# -------------------------------------------------------------------------------------------- the counters of the interventions
def test_counters_grow_with_every_refusal_and_the_line_carries_them():
    lbb.note_refused("rA", need=10, free=1)
    lbb.note_refused("rB")
    lbb.note_drain_skipped()
    line = _close()
    assert "FEATURE-EFFECT name=p0e_lb_budget" in line
    assert "walks=0" in line and "deferred=0" in line and "drain_skipped=1" in line \
        and "refused=2" in line and "escapes=0" in line
    assert "verdict=idle" not in line and "verdict=inactive" not in line


def test_windows_book_only_their_own_deltas_and_idle_windows_stay_silent():
    lbb.note_refused("rA")
    assert "refused=1" in _close()             # first window: one refusal (+ the boot marker)
    assert _close() == ""                      # nothing since: no line every 60 s (B-2)
    lbb.note_refused("rB")
    assert "refused=1" in _close()             # third: ONLY the new refusal, not two


def test_module_import_arms_the_boot_line():
    """Mb4 analogue: without the import's ``_arm()`` a boot whose budget path never runs closes no line (red)."""
    fe.reset_for_tests()                       # no collector left
    importlib.reload(lbb)                      # what unified_cache_components.full_component's import does
    line = _close()
    assert "FEATURE-EFFECT name=p0e_lb_budget" in line, line
    assert ("verdict=idle" in line or "verdict=inactive" in line) and "NO_EFFECT" not in line   # B-1: a FINDING label


def test_boot_line_names_the_form(monkeypatch):
    # switch off by name: inactive (a boot fact), not the graded NO_EFFECT
    monkeypatch.setenv(lbb.ENV, "0")
    lbb.reset_for_tests()
    line = _close()
    assert "verdict=inactive" in line and (lbb.ENV + "=0") in line
    # switch on, but not the Form B solo host: inactive with that reason
    monkeypatch.setenv(lbb.ENV, "20")
    fe.reset_for_tests()
    lbb.reset_for_tests()
    monkeypatch.setattr(lbb, "_solo_state", lambda: False)
    line = _close()
    assert "verdict=inactive" in line and "not_the_Form_B_solo_host" in line
    # the form unknown (formhp_detach not readable): idle, named unknown -- not "not solo" (B-6)
    fe.reset_for_tests()
    lbb.reset_for_tests()
    monkeypatch.setattr(lbb, "_solo_state", lambda: None)
    line = _close()
    assert "verdict=idle" in line and "boot_form_unknown" in line
    # the Form B form itself, a window without load-backs: idle, window scope
    fe.reset_for_tests()
    lbb.reset_for_tests()
    monkeypatch.setattr(lbb, "_solo_state", lambda: True)
    line = _close()
    assert "verdict=idle" in line and "in_this_window" in line and "NO_EFFECT" not in line


def test_switch_off_behaves_like_before(monkeypatch):
    monkeypatch.setenv(lbb.ENV, "0")
    t = SimpleNamespace()
    assert lbb.walk_begin(t) is None           # the old path, byte for byte: no budget book on this pass
    assert lbb.budget_ms() == 0.0
    # Schalter AN with the defaults stays exactly the defaults (Vorgabe AN, never switched off by code):
    monkeypatch.delenv(lbb.ENV, raising=False)
    assert lbb.budget_ms() == lbb.DEFAULT_MS == 20.0
