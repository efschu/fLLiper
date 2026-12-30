# SPDX-License-Identifier: Apache-2.0
"""Z3 #316 -- the fall-back branch of the gapA script starts the OLD image with the OLD image's export, the C1 re-start of the NEW image keeps the member export.

Boot LA14b crash loop: ``rueckfall()`` of ``gapA_la1.sh`` started the base image with the member export (``FLLIPER_FORMHP_EXTERNAL_PEERS=0``, ``FLLIPER_FOREIGN_RANKS`` with ``"mode":"scheduler"``,
``DREI_V100_PEERS=``) -- the base image does not know the member mode and, with four PEER_CARDS and no V100 peer process, crashed. ``gapA_la1_rf.sh`` is the copy that exports the form of ``gapA_v1.sh``
(``EXTERNAL_PEERS=2``, ranks without ``mode`` / ``python``) right before the start of the old image.

Pinned (text of the script, the export lines evaluated by bash -- nothing is started):
  * the export in force at the ``RUECKFALL auf $PREVREL`` start (the old image) has EXTERNAL_PEERS=2 and no ``mode`` / ``python`` key in FOREIGN_RANKS            (red on gapA_la1.sh, green on gapA_la1_rf.sh)
  * the export in force at the ``RUECKFALL C1`` start (the SAME new image) still has EXTERNAL_PEERS=0 and ``"mode":"scheduler"`` for both ranks, with the interpreter       (green on both)
  * the first start of the new image (stage A) is a member export too; the script never sets FLLIPER_FORMHP_V100_AS_RANK (the default ON stays the code's, formhp_topology.py V100_AS_RANK_ENV)
The scripts are read-only here. Where /root is not readable (the CPU test box) the file looks beside itself in ``_gapa_copy/`` and in ``$Z3_GAPA_DIR``; else the tests skip."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).resolve().parent
CANDIDATES = [os.environ.get("Z3_GAPA_DIR", ""), "/tmp", str(HERE / "_gapa_copy")]


def _dir():
    for d in CANDIDATES:
        try:
            if d and (pathlib.Path(d) / "gapA_la1.sh").is_file():
                return pathlib.Path(d)
        except OSError:           # the CPU test box (another user) cannot even stat /root
            continue
    return None


pytestmark = pytest.mark.skipif(_dir() is None, reason="gapA_la1.sh is not on this machine")

EXPORT = re.compile(r"^(\s*)export FORMB_EXTRA_DENV_ADD=.*$", re.M)


def _lines(name):
    return (_dir() / name).read_text(encoding="utf-8").splitlines()


def _export_in_force(name, marker):
    """The value of FORMB_EXTRA_DENV_ADD the shell holds when it reaches the first line containing ``marker``: the LAST export line above it, evaluated by bash (the quoting of the script is kept)."""
    lines = _lines(name)
    at = next(i for i, ln in enumerate(lines) if marker in ln)
    ex = [ln for ln in lines[:at] if EXPORT.match(ln)]
    assert ex, (name, marker)
    r = subprocess.run(["bash", "-c", ex[-1].strip() + '\nprintf "%s" "$FORMB_EXTRA_DENV_ADD"'], capture_output=True, text=True, timeout=20, check=True)
    return r.stdout


def _foreign(val):
    return json.loads(re.search(r"FLLIPER_FOREIGN_RANKS='?(\[.*?\])'?(?:\s|$)", val).group(1))


def _ext(val):
    return re.search(r"FLLIPER_FORMHP_EXTERNAL_PEERS=(\d+)", val).group(1)


OLD = "RUECKFALL auf $PREVREL"
C1 = "RUECKFALL C1: gleiches Image"
LA1, RF = "gapA_la1.sh", "gapA_la1_rf.sh"


def _scripts():
    return [LA1, RF] if (_dir() / RF).is_file() else [LA1]


@pytest.mark.parametrize("name", [pytest.param(LA1, marks=pytest.mark.xfail(strict=True, reason="gapA_la1.sh (live script, not to be edited here) starts the OLD image with the member export: the LA14b crash loop; XPASS = repaired, retire the mark")),
                                  RF])
def test_the_old_image_start_of_the_fallback_has_the_old_export(name):
    if name == RF and not (_dir() / RF).is_file():
        pytest.skip("gapA_la1_rf.sh is not on this machine")
    v = _export_in_force(name, OLD)
    assert _ext(v) == "2", v
    ranks = _foreign(v)
    assert [r["tp_rank"] for r in ranks] == [3, 4] and all("mode" not in r and "python" not in r for r in ranks), ranks


def test_the_rf_copy_is_the_one_that_differs_from_the_old_export_exactly_there():
    if not (_dir() / RF).is_file():
        pytest.skip("gapA_la1_rf.sh is not on this machine")
    assert _export_in_force(LA1, OLD) != _export_in_force(RF, OLD)
    assert _export_in_force(LA1, C1) == _export_in_force(RF, C1)                 # the C1 start of the same image is the same on both


@pytest.mark.parametrize("name", [LA1, RF])
def test_the_c1_restart_of_the_same_image_keeps_the_member_export(name):
    if name == RF and not (_dir() / RF).is_file():
        pytest.skip("gapA_la1_rf.sh is not on this machine")
    v = _export_in_force(name, C1)
    assert _ext(v) == "0", v
    ranks = _foreign(v)
    assert [r["tp_rank"] for r in ranks] == [3, 4] and all(r.get("mode") == "scheduler" and r.get("python", "").endswith("/v100env-1cat-sched/bin/python") for r in ranks), ranks
    assert "DREI_V100_PEERS= " in v + " " or v.endswith("DREI_V100_PEERS="), v        # no lean peer process in a member world


@pytest.mark.parametrize("name", [LA1, RF])
def test_the_script_never_sets_v100_as_rank(name):
    assert "FLLIPER_FORMHP_V100_AS_RANK" not in "\n".join(_lines(name))
