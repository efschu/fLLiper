# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode B1 + B2 (review of 5bd2ae9933, decision 12.11.): the sm70 exchange library is PREBUILT, CHECKED before a boot, and never built from the wrong compiler.

B1  ``peer_lib(SM70)`` caches its .so under a name with the SOURCE HASH; without FLLIPER_FORMHP_GRAPH_LIB_DIR that is the peer's own /tmp and every first boot compiles in the middle of the boot
    (JIT-BUILD=0 violated). Delivered: ``graph_library_path`` (the file name for the current sources, no build, no mkdir); ``build_graph_library(build=False)`` / ``graph_lib(build=False)`` (LOOK
    ONLY: a missing library is a named refusal, nothing is compiled); the peer entry ``--graphlib {check,build,path}`` (``formhp_v100_peer.graphlib_cli``, started like the peer through v100_rank.py) and
    ``formhp_v100_container/v100_graphlib.sh``; the boot line ``FORMHP-V100-GRAPHLIB HIT|MISS`` of ``PeerKernels``.
B2  a profile WITH its own nvcc (sm70) is built with that compiler or not at all: the generic NVCC variable is no fallback (a missing profile nvcc is a named refusal, nothing compiled); a profile
    without a compiler of its own (the default build) still takes NVCC / cuda / PATH.
Pinned (CPU: the make call is a recorded double, no nvcc, no card):
  G1  B2: NVCC set + the sm70 nvcc missing -> named refusal, no make call; NVCC set + default build -> NVCC is used (unchanged)
  G2  ``graph_library_path`` == the path ``build_graph_library`` returns, no directory created, another source = another name
  G3  ``build=False``: missing -> named refusal (path, hash, the build script), nothing compiled, no lock file, no directory; present -> the path, no make; with ``force`` -> refusal; ``graph_lib`` passes it on
  G4  the entry: ``path`` prints the name; ``check`` on a missing library = rc 3 + FAIL line + never a make call; ``check`` on a present one = rc 0, loads with build=False and builds the peer's
      PeerKernels; ``build`` = make with the sm70 nvcc, then the check; ABI drift (PeerKernels raising) = rc 3; ``main`` routes ``--graphlib`` before the peer's required arguments
  G5  the boot line: HIT / MISS (named JIT) / dir UNSET; ``PeerKernels`` says it before ``peer_lib``
  G6  the script: runs the entry under the V100 interpreter with a CLEAN env and no device, mode + --force passed on, the cache directory handed on; usage errors rc 2
MUTANTS (pytest.raises): the old NVCC fallback back in -> G1 red; ``build=False`` ignored (builds anyway) -> G3 red; a check that builds -> G4 red."""

from __future__ import annotations

import os
import stat
import subprocess
import types
from pathlib import Path

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as GO  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402

SM70_NVCC = CP.SM70.nvcc
REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "python" / "flliper" / "srt" / "layers" / "moe" / "formhp_v100_container" / "v100_graphlib.sh"


class _Box:
    """(calls, cache dir) when unpacked; ``present`` = the set of compiler paths this box has."""

    def __init__(self, calls, d, present):
        self.calls, self.d, self.present = calls, d, present

    def __iter__(self):
        return iter((self.calls, self.d))


@pytest.fixture
def box(tmp_path, monkeypatch):
    """make + the box's own nvcc + the sm70 profile's nvcc present; the make call is recorded and 'builds' the target file (the fixture of test_formhp_graph_lib_profile_1112)."""
    calls = []
    d = tmp_path / "cache"
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(d))
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.delenv("FLLIPER_V100_NVCC", raising=False)
    monkeypatch.setattr(GO.shutil, "which", lambda n: "/usr/bin/make" if n == "make" else "/usr/local/cuda/bin/nvcc")
    real_exists = os.path.exists
    present = {"/usr/local/cuda/bin/nvcc", SM70_NVCC}
    monkeypatch.setattr(GO.os.path, "exists", lambda p: True if str(p) in present else real_exists(p))

    def run(cmd, capture_output=True, text=True):
        calls.append(list(cmd))
        with open(cmd[-1], "wb") as f:
            f.write(b"\x7fELF-fake")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(GO.subprocess, "run", run)
    return _Box(calls, d, present)


# ----------------------------------------------------------------------------------------------------------------------------------------
# G1 B2
# ----------------------------------------------------------------------------------------------------------------------------------------
def test_g1_a_profile_with_its_own_nvcc_never_falls_back_to_the_generic_variable(box, monkeypatch):
    calls, d = box
    box.present.discard(SM70_NVCC)
    monkeypatch.setenv("NVCC", "/usr/local/cuda/bin/nvcc")          # the host's compiler (CUDA 13, no sm_70) -- before B2 this WAS the fallback
    with pytest.raises(GO.FormhpTransportUnavailable, match=r"sm70.*cuda-12\.8.*not found.*no substitute"):
        GO.build_graph_library(profile=CP.SM70)
    assert calls == []


def test_g1b_the_default_build_still_takes_the_generic_variable(box, monkeypatch):
    calls, d = box
    monkeypatch.setenv("NVCC", "/opt/other/nvcc")
    GO.build_graph_library()
    assert "NVCC=/opt/other/nvcc" in calls[-1]


def test_g1c_the_profiles_nvcc_present_is_what_is_used_even_with_the_generic_variable_set(box, monkeypatch):
    calls, d = box
    monkeypatch.setenv("NVCC", "/opt/other/nvcc")
    GO.build_graph_library(profile=CP.SM70)
    assert f"NVCC={SM70_NVCC}" in calls[-1] and "NVCC=/opt/other/nvcc" not in calls[-1]


def test_mutant_the_old_nvcc_fallback_is_red(box, monkeypatch):
    """The pre-B2 logic (profile nvcc missing but NVCC set -> build with NVCC) must fail the G1 pin."""
    calls, d = box
    box.present.discard(SM70_NVCC)
    monkeypatch.setenv("NVCC", "/usr/local/cuda/bin/nvcc")
    orig = GO._profile_build
    monkeypatch.setattr(GO, "_profile_build", lambda profile: (orig(profile)[0], "", orig(profile)[2]))   # the mutant: the profile's nvcc is dropped -> the NVCC chain answers
    GO.build_graph_library(profile=CP.SM70)                          # builds with the wrong compiler ...
    with pytest.raises(AssertionError):
        assert calls == []                                           # ... so the pin "nothing compiled" is red


# ----------------------------------------------------------------------------------------------------------------------------------------
# G2 / G3 B1 look-only
# ----------------------------------------------------------------------------------------------------------------------------------------
def test_g2_the_expected_path_is_the_built_path_and_creates_nothing(box):
    calls, d = box
    want = GO.graph_library_path(CP.SM70)
    assert not d.exists() and "libformhp_graph_kernels_sm70_" in want and want.startswith(str(d))
    assert GO.build_graph_library(profile=CP.SM70) == want and len(calls) == 1 and d.exists()
    assert GO.graph_library_path() != want and "sm70" not in GO.graph_library_path()


def test_g2b_other_sources_are_another_file(box, monkeypatch, tmp_path):
    calls, d = box
    a = GO.graph_library_path(CP.SM70)
    src = tmp_path / "k.cu"
    src.write_text("// one\n")
    monkeypatch.setattr(GO, "GRAPH_SOURCES", (str(src),))
    b = GO.graph_library_path(CP.SM70)
    src.write_text("// two\n")
    c = GO.graph_library_path(CP.SM70)
    assert len({a, b, c}) == 3


def test_g3_look_only_missing_is_a_named_refusal_and_compiles_nothing(box):
    calls, d = box
    with pytest.raises(GO.FormhpTransportUnavailable, match=r"no prebuilt graph kernel library for profile sm70 at .*libformhp_graph_kernels_sm70_.*JIT build is refused.*v100_graphlib\.sh"):
        GO.build_graph_library(profile=CP.SM70, build=False)
    assert calls == [] and not d.exists(), "no make, no lock file, no directory"


def test_g3b_look_only_present_returns_the_path_without_make(box):
    calls, d = box
    so = GO.build_graph_library(profile=CP.SM70)
    assert len(calls) == 1
    assert GO.build_graph_library(profile=CP.SM70, build=False) == so and len(calls) == 1
    with pytest.raises(GO.FormhpTransportUnavailable, match="contradict"):
        GO.build_graph_library(profile=CP.SM70, build=False, force=True)


def test_g3c_graph_lib_passes_build_on(box, monkeypatch):
    got = []
    monkeypatch.setattr(GO, "build_graph_library", lambda force=False, profile=None, build=True: got.append(build) or (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(GO, "_LIB", None)
    GO._LIBS.clear()
    with pytest.raises(RuntimeError, match="stop"):
        GO.graph_lib(CP.SM70, build=False)
    with pytest.raises(RuntimeError, match="stop"):
        GO.graph_lib(CP.SM70)
    assert got == [False, True]


def test_mutant_look_only_that_builds_anyway_is_red(box, monkeypatch):
    calls, d = box
    orig = GO.build_graph_library
    monkeypatch.setattr(GO, "build_graph_library", lambda force=False, profile=None, build=True: orig(force=force, profile=profile, build=True))   # the mutant ignores build=False
    GO.build_graph_library(profile=CP.SM70, build=False)
    with pytest.raises(AssertionError):
        assert calls == []


# ----------------------------------------------------------------------------------------------------------------------------------------
# G4 the entry
# ----------------------------------------------------------------------------------------------------------------------------------------
class _KernelsStub:
    made = 0

    def __init__(self):
        type(self).made += 1


@pytest.fixture
def cli(box, monkeypatch, capsys):
    calls, d = box
    loads = []
    monkeypatch.setattr(GO, "graph_lib", lambda profile=None, build=True: loads.append(build) or object())
    _KernelsStub.made = 0
    monkeypatch.setattr(VP, "PeerKernels", _KernelsStub)

    def run(*a):
        rc = VP.graphlib_cli(["--graphlib", *a])
        return rc, capsys.readouterr().out

    return run, calls, d, loads


def test_g4_path_prints_the_expected_file(cli):
    run, calls, d, loads = cli
    rc, out = run("path")
    assert rc == 0 and out.strip() == GO.graph_library_path(CP.SM70) and calls == []


def test_g4b_check_on_a_missing_library_fails_named_and_never_builds(cli):
    run, calls, d, loads = cli
    rc, out = run("check")
    assert rc == 3 and out.startswith("FORMHP-V100-GRAPHLIB-CHECK FAIL FormhpTransportUnavailable: no prebuilt graph kernel library"), out
    assert calls == [] and loads == [] and _KernelsStub.made == 0


def test_g4c_check_on_a_present_library_loads_it_the_peers_way(cli):
    run, calls, d, loads = cli
    GO.build_graph_library(profile=CP.SM70)
    calls.clear()
    rc, out = run("check")
    assert rc == 0 and "FORMHP-V100-GRAPHLIB-CHECK OK path=" in out and "no compiler runs" in out, out
    assert calls == [] and loads == [False] and _KernelsStub.made == 1


def test_g4d_build_runs_make_with_the_sm70_nvcc_then_the_check(cli):
    run, calls, d, loads = cli
    rc, out = run("build")
    assert rc == 0 and len(calls) == 1 and f"NVCC={SM70_NVCC}" in calls[0], (rc, out)
    assert "FORMHP-V100-GRAPHLIB-BUILD OK" in out and "FORMHP-V100-GRAPHLIB-CHECK OK" in out
    assert loads == [False] and _KernelsStub.made == 1
    rc, out = run("build")                                           # idempotent: the file of the current sources exists -> no second make
    assert rc == 0 and len(calls) == 1
    rc, out = run("build", "--force")
    assert rc == 0 and len(calls) == 2


def test_g4e_abi_drift_is_a_named_fail(cli, monkeypatch):
    run, calls, d, loads = cli
    GO.build_graph_library(profile=CP.SM70)

    def drift():
        raise VP.V100PeerError("the sm70 exchange kernels could not be loaded (FormhpTransportUnavailable: graph kernel ABI drift: ...)")

    monkeypatch.setattr(VP, "PeerKernels", drift)
    rc, out = run("check")
    assert rc == 3 and "FAIL V100PeerError" in out and "ABI drift" in out


def test_g4f_the_default_directory_is_the_permanent_one(box, monkeypatch, capsys):
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", raising=False)
    try:
        assert VP.graphlib_cli(["--graphlib", "path"]) == 0
        assert capsys.readouterr().out.startswith("/opt/flliper/v100/graphlib/libformhp_graph_kernels_sm70_")
    finally:
        os.environ.pop("FLLIPER_FORMHP_GRAPH_LIB_DIR", None)


def test_g4g_main_routes_graphlib_before_the_peers_required_arguments(box, monkeypatch, capsys):
    assert VP.main(["--graphlib", "path"]) == 0                      # no --shm-dir / --rank / --bdf
    assert "libformhp_graph_kernels_sm70_" in capsys.readouterr().out


def test_mutant_a_check_that_builds_is_red(cli, monkeypatch):
    run, calls, d, loads = cli
    orig = GO.build_graph_library
    monkeypatch.setattr(GO, "build_graph_library", lambda force=False, profile=None, build=True: orig(force=force, profile=profile, build=True))
    run("check")
    with pytest.raises(AssertionError):
        assert calls == []


# ----------------------------------------------------------------------------------------------------------------------------------------
# G5 the boot line
# ----------------------------------------------------------------------------------------------------------------------------------------
def test_g5_the_boot_line_says_hit_miss_and_unset(box, monkeypatch):
    calls, d = box
    lines = []
    monkeypatch.setattr(VP, "log", lines.append)
    assert VP.graphlib_boot_line(CP.SM70) is False
    assert "MISS (JIT BUILD NOW" in lines[-1] and "JIT-BUILD=0 violated" in lines[-1] and str(d) in lines[-1] and "UNSET" not in lines[-1]
    GO.build_graph_library(profile=CP.SM70)
    assert VP.graphlib_boot_line(CP.SM70) is True and "FORMHP-V100-GRAPHLIB HIT path=" in lines[-1]
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH_LIB_DIR")
    VP.graphlib_boot_line(CP.SM70)
    assert "UNSET: the peer /tmp" in lines[-1]


def test_g5b_peerkernels_says_it_before_it_loads(box, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", raising=False)     # no directory: the peer's own cache, the old load (with a directory it loads prebuilt-only first: review2 test)
    order = []
    monkeypatch.setattr(VP, "graphlib_boot_line", lambda p: order.append("line"))
    import flliper.srt.formhp_peer_graph as PG

    def lib(profile=None):
        order.append("load")
        raise RuntimeError("stop here")

    monkeypatch.setattr(PG, "peer_lib", lib)
    with pytest.raises(VP.V100PeerError, match="could not be loaded"):
        VP.PeerKernels()
    assert order == ["line", "load"]


# ----------------------------------------------------------------------------------------------------------------------------------------
# G6 the script
# ----------------------------------------------------------------------------------------------------------------------------------------
def _fake_python(tmp_path):
    p = tmp_path / "fakepy"
    p.write_text("#!/bin/bash\necho \"ARGS: $*\"\necho \"DIR=${FLLIPER_FORMHP_GRAPH_LIB_DIR:-}\"\necho \"CVD=[${CUDA_VISIBLE_DEVICES-unset}]\"\necho \"NVCC=${NVCC:-unset} HOSTVAR=${HOSTVAR:-unset} V100NVCC=${FLLIPER_V100_NVCC:-unset}\"\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _sh(tmp_path, *args, env=None):
    e = dict(os.environ, VPY=str(_fake_python(tmp_path)), HOSTVAR="x", NVCC="/host/nvcc")
    e.pop("FLLIPER_FORMHP_GRAPH_LIB_DIR", None)
    e.update(env or {})
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=e)


def test_g6_the_script_runs_the_entry_clean_and_without_a_device(tmp_path):
    r = _sh(tmp_path, "check")
    assert r.returncode == 0, r.stderr
    assert "ARGS: -I " in r.stdout and "formhp_v100_container/v100_rank.py --graphlib check" in r.stdout
    assert "DIR=/opt/flliper/v100/graphlib" in r.stdout and "CVD=[]" in r.stdout
    assert "NVCC=unset HOSTVAR=unset V100NVCC=unset" in r.stdout, "a clean env: the host's NVCC and every other variable are not passed on"


def test_g6b_build_makes_the_directory_and_passes_force_and_the_sm70_nvcc_override(tmp_path):
    d = tmp_path / "lib" / "sm70"
    r = _sh(tmp_path, "build", "--force", env={"FLLIPER_FORMHP_GRAPH_LIB_DIR": str(d), "FLLIPER_V100_NVCC": "/x/nvcc"})
    assert r.returncode == 0, r.stderr
    assert d.is_dir() and f"DIR={d}" in r.stdout and "--graphlib build --force" in r.stdout and "V100NVCC=/x/nvcc" in r.stdout


def test_g6c_check_never_creates_the_directory_and_usage_errors_are_rc2(tmp_path):
    d = tmp_path / "nolib"
    assert _sh(tmp_path, "check", env={"FLLIPER_FORMHP_GRAPH_LIB_DIR": str(d)}).returncode == 0
    assert not d.exists()
    assert _sh(tmp_path).returncode == 2
    assert _sh(tmp_path, "frobnicate").returncode == 2
    assert _sh(tmp_path, "check", env={"VPY": str(tmp_path / "nope")}).returncode == 2


def test_g6d_the_script_is_valid_bash():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0
