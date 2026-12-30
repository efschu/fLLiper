# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108 (kvdown-publish): the effect line of the budgeted publish in EVERY boot profile. The boot status of
the stage path is booked once into the FEATURE-EFFECT record (name=kvdown-publish): a window with passes grades as before
(publish_ms against the slice); a window without passes still closes -- ``inactive: <reason>`` where the profile replaces
the compactor pass (KVSTREAM; KV_DOWN=0; PUBLISH_MAX=0) or ``idle`` where nothing was needed. Boot 230v7m showed no line at
all for the feature. Pass/publish paths unchanged. CPU only.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_down as kd  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fwp_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CLOCK = {"t": 0.0}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    kd._reset_publish_state_for_tests()
    kd._BOOT_REASON.clear()
    fe.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    CLOCK["t"] = 0.0
    monkeypatch.setattr(fe, "_clock", lambda: CLOCK["t"])
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    kd._reset_publish_state_for_tests()
    kd._BOOT_REASON.clear()
    fe.reset_for_tests()


def _line(name):
    CLOCK["t"] = 61.0
    lines = [ln for ln in fe.tick(now=61.0) if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_boot_note_books_both_records_and_the_window_reads_inactive():
    """KVSTREAM profile: both stage-path records get their reading; publish names the reason instead of staying quiet."""
    kd.note_boot_status("FORMHP-KVSTREAM: the stage is fixed at the top, no KV-BACK move runs")
    assert fe._FEATURES["kvdown-publish"].counters["boot_status"] == 1.0
    ln = _line("kvdown-publish")
    assert "verdict=inactive" in ln and "inactive:" in ln and "passes=0" in ln and "boot_said=1" in ln, ln


def test_armed_boot_reads_idle_when_no_pass_was_needed():
    kd.note_boot_status("")
    ln = _line("kvdown-publish")
    assert "verdict=idle" in ln and "passes=0" in ln, ln


def test_own_switch_reasons_are_named(monkeypatch):
    """PUBLISH_MAX=0 blocks the publish itself: the line says so even with the stage path armed."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX", "0")
    kd.note_boot_status("")
    ln = _line("kvdown-publish")
    assert "verdict=inactive" in ln and "PUBLISH_MAX=0" in ln, ln


def test_kv_back_off_leaves_the_publish_armed():
    """A34: FLLIPER_FORMHP_KV_BACK=0 gates the stage-back path but NOT the publish (install gates only on KV_DOWN/KVSTREAM,
    formhp_kv_down.py install()): the publish reads idle -- inactive would misstate the effect. Mutant (old labeling that
    took ANY reason as inactive) would show verdict=inactive in the publish line -> red."""
    kd.note_boot_status("FLLIPER_FORMHP_KV_BACK=0")
    CLOCK["t"] = 61.0
    lines = fe.tick(now=61.0)
    pub = [ln for ln in lines if "name=kvdown-publish " in ln]
    back = [ln for ln in lines if "name=kv-back-move " in ln]
    assert len(pub) == 1 and len(back) == 1, lines
    assert "verdict=idle" in pub[0] and "passes=0" in pub[0], pub[0]
    assert "verdict=inactive" in back[0] and "FLLIPER_FORMHP_KV_BACK=0" in back[0], back[0]


def test_kvstream_boot_keeps_the_publish_inactive():
    """KVSTREAM really replaces the compactor pass (install returns None there): inactive stays honest for the publish."""
    kd.note_boot_status("FORMHP-KVSTREAM: the stage is fixed at the top, no KV-BACK move runs")
    CLOCK["t"] = 61.0
    lines = fe.tick(now=61.0)
    pub = [ln for ln in lines if "name=kvdown-publish " in ln]
    assert len(pub) == 1, lines
    assert "verdict=inactive" in pub[0] and "KVSTREAM" in pub[0], pub[0]


def test_publish_passes_still_grade_against_the_slice(monkeypatch):
    """Mutant 'kein Zaehlen': passes would stay 0 and the graded branch never reached. Real pass via the P0C world."""
    kd.note_boot_status("")
    P = _sibling("test_p0c_kvdown_publish_budget_1103")
    kdn, tree, tk, nodes, clk, w = P._kd_world(monkeypatch, n_chains=2, cost_ms=5.0)
    P._run_pass(kdn, clk)
    ln = _line("kvdown-publish")
    assert "passes=1" in ln and "metric=publish_ms" in ln, ln
    assert "issued=2" in ln and "boot_said=" in ln, ln   # the boot note is counted (once direct, once via the kit's scheduler_tick)
    assert "verdict=OK" in ln, ln   # the publish stayed inside the slice's rest (2 x 5 ms of 20 ms)


def test_scheduler_tick_books_the_publish_boot_once(monkeypatch):
    """Integration: the machine's boot line books the publish status through scheduler_tick."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    T = _sibling("test_formhp_kvdown_1028")
    w, t, caps, alloc, tree, s = T._setup(monkeypatch)
    f = fe._FEATURES.get("kvdown-publish")
    assert f is not None, sorted(fe._FEATURES)
    assert f.counters.get("boot_status", 0.0) >= 1.0
    ln = _line("kvdown-publish")
    assert "boot_said=1" in ln and "passes=" in ln, ln   # idle when no pass ran; graded when one did


def test_feature_effect_off_is_the_old_quiet_behaviour(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "0")
    kd.note_boot_status("any")
    CLOCK["t"] = 61.0
    assert fe.tick(now=61.0) == []
