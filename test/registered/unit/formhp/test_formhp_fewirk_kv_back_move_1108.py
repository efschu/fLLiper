# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108 (kv-back-move): the effect line of the stage-back path in EVERY boot profile. The boot status of the
stage path is booked once into the FEATURE-EFFECT record (name=kv-back-move): a window with moves grades as before; a window
without moves still closes with its own line -- ``inactive: <reason>`` where the boot profile replaces the path (KVSTREAM
fixes the stage at the top; FORMHP-KV-BACK=0), ``idle`` where the path could act but nothing was needed. Before this, a
KVSTREAM boot showed NO reading at all for the feature (OFF status lines are no effect measure). Counting only; the shrink/
move paths are unchanged. CPU only.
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

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fw_{name}", Path(__file__).with_name(f"{name}.py"))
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


def test_boot_note_books_the_record_and_the_window_reads_inactive():
    """KVSTREAM profile: one booked boot status, and the window line names the reason instead of staying quiet."""
    kd.note_boot_status("FORMHP-KVSTREAM: the stage is fixed at the top, no KV-BACK move runs")
    f = fe._FEATURES["kv-back-move"]
    assert f.counters["boot_status"] == 1.0
    ln = _line("kv-back-move")
    assert "verdict=inactive" in ln, ln
    assert "inactive:_FORMHP-KVSTREAM:_the_stage_is_fixed_at_the_top,_no_KV-BACK_move_runs" in ln.replace(" ", "_") or \
           "inactive: FORMHP-KVSTREAM: the stage is fixed at the top" in ln, ln
    assert "moves=0" in ln, ln


def test_armed_boot_reads_idle_when_nothing_was_needed():
    kd.note_boot_status("")
    ln = _line("kv-back-move")
    assert "verdict=idle" in ln and "moves=0" in ln, ln


def test_moves_still_grade_against_the_target():
    """With moves the record reads as before: metric ms_per_moved_page against the target (mutant 'kein Zaehlen': moves=0/idle)."""
    kd.note_boot_status("")
    kd.observe_kv_back_move(0.4, 10, 10 * 512 * 1024, 512, {"exec": 0.3})
    ln = _line("kv-back-move")
    assert "moves=1" in ln and "pages=10" in ln, ln
    assert "metric=ms_per_moved_page" in ln and "verdict=OK" in ln, ln


def test_scheduler_tick_books_the_boot_status_once(monkeypatch):
    """Integration: the machine's boot line books the status through scheduler_tick (idle here: no KVSTREAM plan on CPU)."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    T = _sibling("test_formhp_kvdown_1028")
    w, t, caps, alloc, tree, s = T._setup(monkeypatch)
    f = fe._FEATURES.get("kv-back-move")
    assert f is not None, sorted(fe._FEATURES)
    assert f.counters.get("boot_status", 0.0) >= 1.0
    ln = _line("kv-back-move")
    assert "moves=" in ln, ln   # idle when no move ran; graded when one did


def test_feature_effect_off_is_the_old_quiet_behaviour(monkeypatch):
    """FLLIPER_FEATURE_EFFECT=0: nothing is registered, no line -- exactly the old behavior; the boot path itself is untouched."""
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "0")
    kd.note_boot_status("any")
    kd.observe_kv_back_move(1.0, 10, 100, 10, {})
    CLOCK["t"] = 61.0
    assert fe.tick(now=61.0) == []


def test_kv_down_off_reads_inactive_not_armed(monkeypatch):
    """Review fewirkung-1108 A-1: with FLLIPER_FORMHP_KV_DOWN=0 the page move (KvDown._pass) never runs -- inactive, not idle."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN", "0")
    T = _sibling("test_formhp_kvdown_1028")
    T._setup(monkeypatch)
    ln = _line("kv-back-move")
    assert "verdict=inactive" in ln and "FLLIPER_FORMHP_KV_DOWN=0" in ln, ln
