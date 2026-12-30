# SPDX-License-Identifier: Apache-2.0
"""The warm phases' prompts belong to the start that sends them: the disk store of the start before does not know them, and the phases of one start still find each other's."""
from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_cxxrec as rec
from flliper.srt import formhp_cxxwarm as cw
from flliper.srt import formhp_pool_rebuild as rb
from flliper.srt.mem_cache.utils import get_hash_str
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 64


@pytest.fixture
def start(monkeypatch):
    """Another start of the server: another launcher, or the same pid and later."""
    def at(name):
        monkeypatch.setattr(cw, "_START", [name] if name else [])
    at(None)
    return at


def pages(rid, extra_key=None):
    """The names of a warm prompt's pages in the store."""
    return get_hash_str(cw.prompt_ids(0, 2112), None, page_size=PAGE, extra_key=cw.own_texts(rid, extra_key))


def test_the_store_of_the_start_before_does_not_know_them(start):
    start("formhp-cxxwarm-7-100")
    before = pages("formhp-cxxwarm-rec-grow-0-2")
    start("formhp-cxxwarm-7-900")
    assert not set(before) & set(pages("formhp-cxxwarm-rec-grow-0-2")), "the first page already has another name: nothing is read back"


def test_the_phases_of_one_start_find_each_other(start):
    assert pages("formhp-cxxwarm-rec-prewarm-0-1") == pages("formhp-cxxwarm-rec-greedy-bs8-3-20") == pages(rb.PROOF + "first-1")


@pytest.mark.parametrize("rid", ["chatcmpl-1", "HEALTH_CHECK_1", "boot-warmup-1", "probe-cache-1", "", None, 7])
def test_nobody_else_is_touched(start, rid):
    assert cw.own_texts(rid, None) is None and cw.own_texts(rid, "salt") == "salt"
    assert cw.own_texts("formhp-cxxwarm-x", "salt") == "salt", "a warm prompt that names its own namespace keeps it"


def test_every_request_the_recorder_makes_is_one(start):
    specs = [s for ph in rec.build_phases(2, 2048, 8, 16384) for s in rec.phase_specs(ph, 32000)]
    assert specs and all(cw.own_texts(s["rid"], None) == cw._START[0] for s in specs)


def test_one_name_for_the_processes_of_a_launcher(start):
    """Two ranks of one launcher say the same, this process (another launcher's child) says something else."""
    ask = "import sys; sys.path[:0] = %r; from flliper.srt import formhp_cxxwarm as c; print(c._start_name())" % (sys.path,)
    both = "import subprocess, sys; [print(subprocess.run([sys.executable, '-c', sys.argv[1]], capture_output=True, text=True).stdout.split()[-1]) for _ in range(2)]"
    a, b = subprocess.run([sys.executable, "-c", both, ask], capture_output=True, text=True, timeout=120).stdout.split()
    assert a == b and a.startswith(cw.RID_PREFIX) and a != cw._start_name()


def test_the_intake_asks_for_every_request():
    from flliper.srt.managers import scheduler as sch

    tree = ast.parse(pathlib.Path(sch.__file__).read_text())
    intake = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_handle_generate_request_impl")
    made = [k.value for c in ast.walk(intake) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "Req" for k in c.keywords if k.arg == "extra_key"]
    assert made and all(ast.unparse(v) == "_cxxwarm_mod.own_texts(recv_req.rid, recv_req.extra_key)" for v in made), [ast.unparse(v) for v in made]
