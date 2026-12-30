# SPDX-License-Identifier: Apache-2.0
"""A switch that a test file sets while it is imported holds for that file's tests only (conftest.py beside this file).

24.12.: nine files of the decode folder pin the planner of before 18.11. at their import; in every run with one of them all tests of the process ran without the one
distributor the server plans with."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FILES = {
    "test_a_pins.py": """
import os
os.environ.setdefault("FLLIPER_SWITCH_OF_THIS_TEST", "0")
os.environ["FLLIPER_SECOND_OF_THIS_TEST"] = "x"
HELPER = 1

def test_mine():
    assert (os.environ["FLLIPER_SWITCH_OF_THIS_TEST"], os.environ["FLLIPER_SECOND_OF_THIS_TEST"]) == ("0", "x")
""",
    "test_b_plain.py": """
import os

def test_the_default_of_the_server():
    assert "FLLIPER_SWITCH_OF_THIS_TEST" not in os.environ and "FLLIPER_SECOND_OF_THIS_TEST" not in os.environ
""",
    "test_c_uses_a.py": """
import os
from test_a_pins import HELPER

def test_with_the_siblings_switches():
    assert HELPER == 1 and os.environ["FLLIPER_SWITCH_OF_THIS_TEST"] == "0"
""",
    "test_d_says_a.py": """
\"\"\"names "test_a_pins" only in words\"\"\"
import os

def test_words_are_no_import():
    assert "FLLIPER_SWITCH_OF_THIS_TEST" not in os.environ
""",
}


def _run(tmp_path, **env):
    for name, text in FILES.items():
        (tmp_path / name).write_text(text)
    e = {k: v for k, v in os.environ.items() if not k.startswith("FLLIPER_")}
    e.update(env)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)], capture_output=True, text=True,
                          env=e, cwd=str(tmp_path), timeout=120)


def test_a_switch_set_at_import_holds_for_its_own_file_and_those_that_import_it(tmp_path):
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    r = _run(tmp_path)
    assert r.returncode == 0 and "4 passed" in r.stdout, r.stdout[-3000:]


def test_without_it_the_whole_run_has_the_switch(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 1 and "2 failed, 2 passed" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("value", ["1"])
def test_a_value_given_to_the_whole_run_stays(tmp_path, value):
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    r = _run(tmp_path, FLLIPER_SWITCH_OF_THIS_TEST=value)
    assert "assert ('1', 'x') == ('0', 'x')" in r.stdout and "4 failed" in r.stdout, r.stdout[-3000:]


HARNESS = {
    "python/flliper/__init__.py": "",
    "python/flliper/test/__init__.py": "",
    "python/flliper/test/harness.py": """
import os
os.environ.setdefault("FLLIPER_GUARD_OF_THIS_TEST", "1")
class Case: pass
""",
    "test/registered/unit/test_a_guarded.py": """
import os
from flliper.test.harness import Case

def test_the_guard_is_armed():
    assert os.environ.get("FLLIPER_GUARD_OF_THIS_TEST") == "1"
""",
    "test/registered/unit/test_b_guarded_too.py": """
import os
from flliper.test import harness

def test_the_guard_is_armed_for_the_second_file_as_well():
    assert os.environ.get("FLLIPER_GUARD_OF_THIS_TEST") == "1"
""",
    "test/registered/unit/test_c_plain.py": """
import os

def test_no_guard_where_the_harness_is_not_used():
    assert "FLLIPER_GUARD_OF_THIS_TEST" not in os.environ
""",
}


def test_what_the_harness_sets_at_its_import_stands_for_every_file_that_uses_it(tmp_path):
    """main-1224: ``flliper.test.test_utils`` arms the strict guard of the server's arguments. The package is imported once, by the first file that names it."""
    for name, text in HARNESS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    unit = tmp_path / "test/registered/unit"
    shutil.copy(Path(__file__).with_name("conftest.py"), unit / "conftest.py")
    e = {k: v for k, v in os.environ.items() if not k.startswith("FLLIPER_")}
    e["PYTHONPATH"] = str(tmp_path / "python")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(unit)], capture_output=True, text=True, env=e, cwd=str(tmp_path), timeout=120)
    assert r.returncode == 0 and "3 passed" in r.stdout, r.stdout[-3000:]
