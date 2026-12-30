"""pd61: FLLIPER_GIL_SWITCH_INTERVAL_MS for D AND the PD group's processes, the value named in the logs.

The launcher sets 0.2 ms for every earlier operation (pdflip/launcher.py setdefault); the Mistral start's docker run and the P group's
``env -i`` processes bypass it -- CPython's 5 ms then (scheduler.py: a page read beside a busy thread 20.6 ms at 5 ms, 1.07 ms at 0.2 ms).
"""

import os
import sys

import pytest

from flliper.srt import formhp_gilclock as G

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def test_the_value_is_set_and_named():
    got = []
    line = G.env_switch_interval({"FLLIPER_GIL_SWITCH_INTERVAL_MS": "0.2"}, setter=got.append, getter=lambda: 0.0002)
    assert got == [pytest.approx(0.0002)]
    assert line == "FORMHP-GIL switch interval 0.200 ms (FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2)"


def test_unset_and_bad_values_leave_the_interpreter_alone():
    got = []
    line = G.env_switch_interval({}, setter=got.append, getter=lambda: 0.005)
    assert got == [] and line == "FORMHP-GIL switch interval 5.000 ms (unset: the interpreter's default)"
    line = G.env_switch_interval({"FLLIPER_GIL_SWITCH_INTERVAL_MS": "fast"}, setter=got.append, getter=lambda: 0.005)
    assert got == [] and "ignored (not a number)" in line and "5.000 ms" in line
    G.env_switch_interval({"FLLIPER_GIL_SWITCH_INTERVAL_MS": "0"}, setter=got.append, getter=lambda: 0.00005)
    assert got == [pytest.approx(0.00005)]                       # the floor, never 0 (CPython refuses 0)


def test_the_real_interpreter_takes_it():
    old = sys.getswitchinterval()
    try:
        line = G.env_switch_interval({"FLLIPER_GIL_SWITCH_INTERVAL_MS": "0.2"})
        assert sys.getswitchinterval() == pytest.approx(0.0002, rel=1e-6)
        assert "0.200 ms" in line
    finally:
        sys.setswitchinterval(old)


def test_the_p_process_sets_it_before_its_boot(monkeypatch, capsys):
    from flliper.srt import formhp_pdv100_proc as P

    seen = {}

    class Stop(Exception):
        pass

    def fake_boot(*a, **k):
        seen["interval"] = sys.getswitchinterval()
        raise Stop()

    old = sys.getswitchinterval()
    monkeypatch.setattr(P, "boot", fake_boot)
    monkeypatch.setenv("FLLIPER_GIL_SWITCH_INTERVAL_MS", "0.2")
    try:
        with pytest.raises(Stop):
            P.main(["--role", "s1", "--ckpt", "/nonexistent", "--group", "/nonexistent"])
    finally:
        sys.setswitchinterval(old)
    assert seen["interval"] == pytest.approx(0.0002, rel=1e-6)        # set before the boot's threads start
    out = capsys.readouterr().out
    assert "PDV100-PROC s1 FORMHP-GIL switch interval 0.200 ms (FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2)" in out


def test_the_scheduler_names_it_once_the_logger_stands():
    # an INFO line before configure_scheduler_process goes nowhere (scheduler.py's own note on the Triton-cache report)
    src = open(os.path.join(ROOT, "python", "flliper", "srt", "managers", "scheduler.py")).read()
    body = src[src.index("def run_scheduler_process("):]
    i_set = body.index('os.environ.get("FLLIPER_GIL_SWITCH_INTERVAL_MS"')
    i_cfg = body.index("configure_scheduler_process(")
    i_line = body.index('"FORMHP-GIL switch interval %.3f ms (%s)"')
    assert i_set < i_cfg < i_line
