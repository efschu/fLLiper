# SPDX-License-Identifier: Apache-2.0
"""A start of Flash-Next clears the experts' store that an earlier start has left on the tmpfs, and nothing else. What does not carry the server's mark is somebody's: the start is refused, says what it
is, and has removed nothing, its own leftovers included.

``preflight_state`` of the start script itself runs here, over folders that stand for the tmpfs and for /proc."""
from __future__ import annotations

import os
import re
import subprocess

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "docker", "pdflip-release", "entrypoint.sh")
FUNCTIONS = ("preflight_state", "clean_tmpfs_store", "mark_tmpfs_store")


def _script():
    text = open(SCRIPT, encoding="utf-8").read()
    got = [re.search(rf"^{name}\(\) \{{.*?^\}}$", text, re.M | re.S) for name in FUNCTIONS]
    return "\n".join([*re.findall(r"^STORE_MARK=.*$", text, re.M), *(m.group(0) for m in got if m)])


@pytest.fixture
def machine(tmp_path):
    for d in ("tmpfs", "proc/77", "elsewhere"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "proc/77/cmdline").write_bytes(b"bash\0-c\0pgrep flliper::scheduler\0")
    return tmp_path


def _start(top, leaf="fnFL2", more=""):
    """The part of a start that looks after the store. -> (rc, what it said)"""
    pre = f"""
set -Eeuo pipefail
cd {top}; GIB=1073741824; EVIDENCE_DIR=$PWD/state/evidence; STORE_ROOT=$PWD/state/store; GPU_ARB=$PWD/state/arb; SGLANG_WEG2_TMS_OUT_DIR=$PWD/state/tms; ARB_SEED=$PWD/state/none
PROFILE_TMPFS_STORE=$PWD/tmpfs
PROFILE_ARGS=(--model /m --env-p "A=1;FLLIPER_MOE_EXPERT_STORE_DIR=$PWD/tmpfs/{leaf};B=2" --env-d "FLLIPER_MOE_EXPERT_STORE_DIR=$PWD/tmpfs/{leaf}")
say() {{ echo "say $*"; }}
refuse() {{ say "REFUSED $1: $2"; exit 3; }}
refuse_value() {{ refuse "$1" "$3"; }}
seed_profile_files() {{ :; }}
stat() {{ echo tmpfs; }}
df() {{ echo size; echo $(( 80 * GIB )); }}
{more}
"""
    r = subprocess.run(["bash", "-c", pre + _script().replace("/proc/", f"{top}/proc/") + "\npreflight_state\n"], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


def _ranks_write(top, leaf="fnFL2"):
    """What the server's ranks do then (expert_store.open_store_uncached)."""
    d = top / "tmpfs" / leaf
    os.makedirs(d, exist_ok=True)
    (d / "layer0.w1").write_bytes(b"\1" * 4096)
    (d / "layer0.w1.rank0.json").write_text("{}")
    (d / "more").mkdir(exist_ok=True)
    (d / "more" / "layer1.w1").write_bytes(b"\2" * 4096)


def _all(top):
    """{path: what is there} of everything below the tmpfs and the folder outside of it."""
    out = {}
    for d in ("tmpfs", "elsewhere"):
        for p in sorted((top / d).rglob("*")):
            out[str(p.relative_to(top))] = os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else None
    return out


SOMEBODYS = {
    "a file": lambda t: (t / "tmpfs" / "notes.txt").write_text("mine"),
    "a hidden file": lambda t: (t / "tmpfs" / ".notes").write_text("mine"),
    "a folder": lambda t: ((t / "tmpfs" / "their data").mkdir(), (t / "tmpfs" / "their data" / "x").write_text("mine")),
    "an empty folder": lambda t: (t / "tmpfs" / "later").mkdir(),
    "a folder with another mark": lambda t: ((t / "tmpfs" / "other").mkdir(), (t / "tmpfs" / "other" / ".from-flliper").write_text("something\n")),
    "a link to a folder": lambda t: ((t / "elsewhere" / "y").write_text("mine"), (t / "elsewhere" / ".from-flliper").write_text("link\n"), (t / "tmpfs" / "link").symlink_to(t / "elsewhere")),
}


def test_a_start_clears_what_an_earlier_one_has_left(machine):
    rc, out = _start(machine)
    assert rc == 0 and "cleared" not in out, out
    _ranks_write(machine)                                        # (and the server is killed: nothing tidies up behind it)
    rc, out = _start(machine)
    assert rc == 0 and "cleared" in out, out
    assert not [p for p in _all(machine) if "layer" in p or "more" in p], "the rows of the server before still take the memory"
    _ranks_write(machine)
    assert _start(machine)[0] == 0                                # and so on, start behind start


def test_another_formats_store_goes_as_well(machine):
    assert _start(machine, "fnFL2")[0] == 0
    _ranks_write(machine, "fnFL2")
    assert _start(machine, "gguf")[0] == 0
    assert [p for p, what in _all(machine).items() if what is None] == ["tmpfs/gguf"]


@pytest.mark.parametrize("what", list(SOMEBODYS))
def test_somebody_elses_stays_and_the_start_is_refused(machine, what):
    SOMEBODYS[what](machine)                                      # before the first start
    before = _all(machine)
    rc, out = _start(machine)
    assert _all(machine) == before, "the start has removed what is not its own"
    assert rc == 3 and "REFUSED STORE" in out and "Nothing was removed" in out, out


@pytest.mark.parametrize("what", list(SOMEBODYS))
def test_it_stays_beside_the_leftovers_of_a_killed_start(machine, what):
    assert _start(machine)[0] == 0
    _ranks_write(machine)
    SOMEBODYS[what](machine)
    before = _all(machine)
    for _ in range(2):                                            # the refused start itself changes nothing either
        rc, out = _start(machine)
        assert _all(machine) == before, "the start has removed what is not its own"
        assert rc == 3 and "Nothing was removed" in out and "(1 in all)" in out, out


def test_a_store_without_the_mark_is_named_and_stays(machine):
    """One an image has left that did not leave a mark yet, or a folder somebody has given the same name."""
    _ranks_write(machine)
    before = _all(machine)
    rc, out = _start(machine)
    assert rc == 3 and "fnFL2" in out and _all(machine) == before, out


def test_a_copy_of_the_store_under_another_name_stays(machine):
    assert _start(machine)[0] == 0
    _ranks_write(machine)
    os.rename(machine / "tmpfs" / "fnFL2", machine / "tmpfs" / "kept")
    before = _all(machine)
    rc, out = _start(machine)
    assert rc == 3 and "kept" in out and _all(machine) == before, out


def test_a_start_that_is_killed_while_it_clears_leaves_the_next_one_its_mark(machine):
    assert _start(machine)[0] == 0
    _ranks_write(machine)
    rc, _out = _start(machine, more="""find() { case "$*" in *-delete*) command find "$@" -quit; kill -9 $$ ;; *) command find "$@" ;; esac; }""")      # one entry is gone, then the start is
    assert rc == -9 and len([p for p in _all(machine) if "layer" in p]) == 2
    rc, out = _start(machine)
    assert rc == 0 and "cleared" in out and not [p for p in _all(machine) if "layer" in p], out


def test_nothing_goes_while_a_server_of_this_container_runs(machine):
    assert _start(machine)[0] == 0
    _ranks_write(machine)
    (machine / "proc/77/cmdline").write_bytes(b"flliper::scheduler_TP0\0")
    before = _all(machine)
    rc, out = _start(machine)
    assert rc == 3 and "still alive" in out and _all(machine) == before, out


def test_the_ranks_take_the_folder_as_it_is(machine):
    """The mark is no sentinel of rows, and the folder may be there before the ranks."""
    from flliper.srt.layers.moe import store_adopt

    assert _start(machine)[0] == 0
    assert (machine / "tmpfs/fnFL2/.from-flliper").read_text() == "fnFL2\n"
    assert store_adopt._SENTINEL_RE.match(".from-flliper") is None
