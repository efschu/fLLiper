# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108 (kvcopy): the effect reading once per boot independently of the first copy. The boot status of the
stage path is booked into the FEATURE-EFFECT record (name=kvcopy): copies grade as before against host_ms_per_GiB_moved; a
window without copies still closes -- ``inactive: <reason>`` where the profile fixes the stage at the top (KVSTREAM) or the
switch is off, ``idle`` where moves were simply not needed. Boot 230v7m had NO kvcopy line at all (its ON line waited for a
first copy that a KVSTREAM boot never needed). Copy paths unchanged. CPU only.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fwc_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CLOCK = {"t": 0.0}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    V._KVCOPY.update(proven=False, tiled_broken=False, tiled_errors=0, said=False, boot_reason="")
    fe.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    CLOCK["t"] = 0.0
    monkeypatch.setattr(fe, "_clock", lambda: CLOCK["t"])
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    fe.reset_for_tests()


def _line(name):
    CLOCK["t"] = 61.0
    lines = [ln for ln in fe.tick(now=61.0) if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_boot_note_guarantees_the_line_without_a_single_copy():
    """KVSTREAM profile: the boot note alone makes the window close with the reading -- inactive with the reason."""
    V.note_boot_status("FORMHP-KVSTREAM: the stage is fixed at the top, no KV-BACK move runs")
    assert fe._FEATURES["kvcopy"].counters["boot_status"] == 1.0
    ln = _line("kvcopy")
    assert "verdict=inactive" in ln and "window_copies=0" in ln and "boot_said=1" in ln, ln
    assert "inactive:" in ln and "KVSTREAM" in ln, ln


def test_armed_boot_reads_idle_when_no_move_was_needed():
    V.note_boot_status("")
    ln = _line("kvcopy")
    assert "verdict=idle" in ln and "window_copies=0" in ln, ln


def test_copies_count_in_the_path_and_grade_against_the_target():
    """Mutant 'kein Zaehlen': window_copies would be 0 and the graded branch never reached."""
    V.note_boot_status("")
    V._kvcopy_note("tiled", 0.2, 64 * (1 << 20), 8)   # 0.2 host ms for 64 MiB = 3.2 ms/GiB <= target 5
    c = fe._FEATURES["kvcopy"].counters
    assert c["path_tiled"] == 1.0 and c["pages"] == 8.0 and c["mib"] == 64.0
    ln = _line("kvcopy")
    assert "window_copies=1" in ln and "tiled=1" in ln and "chunked=0" in ln, ln
    assert "window_pages=8" in ln and "window_mib=64" in ln, ln
    assert "metric=host_ms_per_GiB_moved" in ln and "verdict=OK" in ln, ln


def test_scheduler_tick_books_the_kvcopy_boot_once(monkeypatch):
    """Integration: the machine's boot line books the kvcopy status through scheduler_tick."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    T = _sibling("test_formhp_kvdown_1028")
    w, t, caps, alloc, tree, s = T._setup(monkeypatch)
    f = fe._FEATURES.get("kvcopy")
    assert f is not None, sorted(fe._FEATURES)
    assert f.counters.get("boot_status", 0.0) >= 1.0
    ln = _line("kvcopy")
    assert "verdict=idle" in ln, ln


def test_feature_effect_off_is_the_old_quiet_behaviour(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "0")
    V.note_boot_status("any")
    V._kvcopy_note("chunked", 1.0, 1 << 20, 1)
    CLOCK["t"] = 61.0
    assert fe.tick(now=61.0) == []


def test_kv_down_off_reads_inactive_not_armed(monkeypatch):
    """Review fewirkung-1108 A-1: FLLIPER_FORMHP_KV_DOWN=0 installs no compactor -- no KV-BACK move, no Form B page copier -- so
    the boot line of kvcopy reads inactive with the switch, not "idle: armed" (through scheduler_tick's boot block)."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN", "0")
    T = _sibling("test_formhp_kvdown_1028")
    T._setup(monkeypatch)
    ln = _line("kvcopy")
    assert "verdict=inactive" in ln and "FLLIPER_FORMHP_KV_DOWN=0" in ln, ln
