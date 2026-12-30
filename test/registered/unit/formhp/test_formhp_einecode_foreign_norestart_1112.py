# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-g (12.11.2026, Linie A): a STATIC fault of a foreign rank ends the container WITHOUT a docker restart.

The marker ``$DREI_TMP/boot_fail_norestart`` (drei_init.sh §14e: container ends rc 0 = no restart; a crash without the marker keeps ``--restart on-failure``) is written by the
gate's ``ForeignRankStaticFault`` (engine launch closure) and by an rc-78 death of a foreign rank in ``Engine._scheduler_died_error``; an rc-1 death and a plain mp process leave no marker.
Mutant: the marker not written (red).
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_gate as g  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ENGINE = os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")


def _dead_foreign(tmp_path, code):
    entry = tmp_path / f"entry{code}.py"
    entry.write_text(f"import sys\nsys.exit({code})\n")
    spec = fr.ForeignRankSpec(tp_rank=3, python=sys.executable, wrapper="", entry=str(entry), bdf="b")
    proc, reader = fr.launch_scheduler_rank(spec, "/tmp/p.pkl")
    proc.join(30)
    from flliper.srt.utils import common

    common._LATE_STOP_PIDS.discard(proc.pid)
    return proc


def _engine():
    import importlib

    return importlib.import_module("flliper.srt.entrypoints.engine")


def test_mark_no_restart_writes_the_marker_drei_init_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    assert g.mark_no_restart("FOREIGN-RANK static fault: test") is True
    text = (tmp_path / "boot_fail_norestart").read_text()
    assert "FOREIGN-RANK static fault: test" in text and f"pid={os.getpid()}" in text


def test_rc_78_death_of_a_foreign_rank_writes_the_marker_and_names_it(tmp_path, monkeypatch):
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    err = _engine()._scheduler_died_error(0, _dead_foreign(tmp_path, 78))
    assert "exit code: 78" in str(err) and "STATIC fault" in str(err)
    assert "ended rc 78" in (tmp_path / "boot_fail_norestart").read_text()


def test_rc_1_death_of_a_foreign_rank_keeps_the_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    err = _engine()._scheduler_died_error(0, _dead_foreign(tmp_path, 1))
    assert "exit code: 1" in str(err) and "STATIC" not in str(err)
    assert not (tmp_path / "boot_fail_norestart").exists(), "a crash keeps the docker restart (drei_init: rc != 0)"


def test_a_plain_process_death_leaves_no_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    p = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(78)"])
    p.wait()
    proc = type("P", (), {"join": lambda self, timeout=None: None, "exitcode": 78, "name": "mp"})()
    _engine()._scheduler_died_error(0, proc)
    assert not (tmp_path / "boot_fail_norestart").exists(), "only the foreign rank's 78 means the entry's static fault"


def test_engine_marks_a_gate_static_fault_before_it_raises():
    src = open(ENGINE).read()
    a = src.index("foreign_rank_gate.gate_all(_foreign_cards, server_args.tp_size)")
    seg = src[a:a + 600]
    assert "except foreign_rank_gate.ForeignRankStaticFault" in seg and "mark_no_restart(" in seg and seg.index("mark_no_restart(") < seg.index("raise")


def test_mutant_marker_not_written_is_red(tmp_path, monkeypatch):
    src = open(g.__file__).read()
    old = "        _formhp_boot_fail_norestart(why)\n        return True\n"
    assert src.count(old) == 1
    import importlib.util

    p = tmp_path / "gate_mut.py"
    p.write_text(src.replace(old, "        return False\n").replace("        d = os.environ.get(\"DREI_TMP\", \"/tmp/htsglang\")\n        os.makedirs(d, exist_ok=True)\n        with open(os.path.join(d, \"boot_fail_norestart\"), \"w\") as f:", "        d = os.environ.get(\"DREI_TMP\", \"/tmp/htsglang\")\n        return False\n        with open(os.path.join(d, \"boot_fail_norestart\"), \"w\") as f:"))
    spec = importlib.util.spec_from_file_location("gate_mut2", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gate_mut2"] = m
    spec.loader.exec_module(m)
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    m.mark_no_restart("x")
    assert not (tmp_path / "boot_fail_norestart").exists(), "the mutant writes no marker (test_mark_no_restart_writes_the_marker_drei_init_reads pins it)"
