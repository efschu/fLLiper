# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R1 (decision 12.11.): ``graph_lib(profile)`` / ``peer_lib(profile)`` -- the exchange / peer kernels are built for the CARD PROFILE from the SAME sources.

The V100 peer USED TO build its own copy of the same two .cu files for sm_70 (``formhp_v100_peer.build_kernels``, deleted by A-R1); the normal peer code (``formhp_peer_graph``) loads
``formhp_graph_ops.graph_lib()`` -- sm_86 + sm_120 only. One code means ONE builder: ``build_graph_library(profile=...)`` takes the compiler and the ``-gencode``
list from ``formhp_card_profile.CardProfile`` (``nvcc`` / ``gencode``), caches the library under its own name per profile and leaves the default build
byte-for-byte as it was.

Pinned (CPU: the make call is a recorded double, no nvcc runs):
  * no profile / a profile without own compiler settings (sm86, sm120) = the default build: same path, no NVCC= override from the profile, no ARCH=;
  * sm70: ``NVCC=<profile nvcc>`` and ``ARCH=<profile gencode>`` on the make line, the library path carries the profile name, the cache tag differs from the default's;
  * the profile's nvcc missing on this box -> a NAMED refusal (build on the box that has it), never a silent fallback to the box's own nvcc;
  * graph_lib / peer_lib keep one loaded library PER profile key (the default and sm70 never share a handle);
  * a profile may be passed by name.
  * A-R1 (review 12.11.): ``PeerKernels`` loads ``peer_lib(SM70)`` and the V100 peer module has NO build of its own (no ``build_kernels``, no nvcc line); the build arguments of a card come
    from ONE place, ``CardProfile.make_args()`` / ``cache_suffix()`` (``graph_ops._profile_build`` parses them): an sm70 build takes ``FLLIPER_V100_NVCC`` and never the host's FLLIPER_NVCC
    (CUDA 13, no sm_70), the default profiles take FLLIPER_NVCC.
MUTANT (pytest.raises): the build ignores the profile -> the sm70 pin must go red; the profile's nvcc overridden by FLLIPER_NVCC -> the one-source pin goes red."""

from __future__ import annotations

import os
import types

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as GO  # noqa: E402

SM70_NVCC = CP.SM70.nvcc


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A box with make + the box's own nvcc and the sm70 profile's nvcc; the make call is recorded and 'builds' the target file."""
    calls = []
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path))
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.setattr(GO.shutil, "which", lambda n: "/usr/bin/make" if n == "make" else "/usr/local/cuda/bin/nvcc")
    real_exists = os.path.exists
    monkeypatch.setattr(GO.os.path, "exists", lambda p: True if str(p) in ("/usr/local/cuda/bin/nvcc", SM70_NVCC) else real_exists(p))

    def run(cmd, capture_output=True, text=True):
        calls.append(list(cmd))
        with open(cmd[-1], "wb") as f:
            f.write(b"\x7fELF-fake")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(GO.subprocess, "run", run)
    return calls, tmp_path


def test_no_profile_and_a_profile_without_compiler_settings_are_the_default_build(box):
    calls, tmp = box
    so0 = GO.build_graph_library()
    so86 = GO.build_graph_library(profile=CP.SM86)
    so120 = GO.build_graph_library(profile="sm120")
    assert so0 == so86 == so120 and len(calls) == 1                           # the same cached default library, built once
    cmd = calls[0]
    assert "NVCC=/usr/local/cuda/bin/nvcc" in cmd and not any(a.startswith("ARCH=") for a in cmd)
    assert os.path.basename(so0).startswith("libformhp_graph_kernels_") and "sm70" not in so0


def test_sm70_takes_the_profiles_nvcc_and_gencode_from_the_same_sources(box):
    calls, tmp = box
    so0 = GO.build_graph_library()
    so70 = GO.build_graph_library(profile=CP.SM70)
    assert so70 != so0 and "libformhp_graph_kernels_sm70_" in so70
    cmd = calls[-1]
    assert f"NVCC={SM70_NVCC}" in cmd and f"ARCH={CP.SM70.gencode}" in cmd
    assert cmd.index(f"ARCH={CP.SM70.gencode}") < len(cmd) - 1 and cmd[-1].startswith(so70)         # the ARCH override sits before the target
    assert GO._sources_tag() != GO._sources_tag(*GO._profile_build(CP.SM70))                       # another generation = another cache key
    assert GO.build_graph_library(profile="sm70") == so70 and len(calls) == 2                       # by name, and cached


def test_the_profiles_nvcc_missing_on_this_box_is_a_named_refusal(box, monkeypatch):
    calls, tmp = box
    real = GO.os.path.exists
    monkeypatch.setattr(GO.os.path, "exists", lambda p: False if str(p) == SM70_NVCC else real(p))
    with pytest.raises(GO.FormhpTransportUnavailable, match="sm70.*cuda-12.8.*not found"):
        GO.build_graph_library(profile=CP.SM70)
    assert calls == []                                                                              # nothing was compiled with the wrong compiler


def test_graph_lib_and_peer_lib_keep_one_handle_per_profile(box, monkeypatch):
    import ctypes

    from flliper.srt import formhp_peer_graph as PG

    calls, tmp = box
    want = (ctypes.sizeof(GO.DoorEndpointC), ctypes.sizeof(GO.XchgEndpointC), GO.XchgEndpointC.deadline_ns.offset, GO.XchgEndpointC.counter_base.offset,
            GO.DoorEndpointC.deadline_ns.offset, GO.DoorEndpointC.trace.offset, GO.XCHG_UNROLL_MAX, 512)

    class _Abi:
        argtypes = None
        restype = None

        def __call__(self, buf, n):
            for i, v in enumerate(want):
                buf[i] = v
            return 8

    class FakeLib:
        def __init__(self, path):
            self.path = path
            self.formhp_graph_abi = _Abi()

        def __getattr__(self, name):                                  # any launcher: a stand-in that accepts argtypes / restype
            f = types.SimpleNamespace(argtypes=None, restype=None)
            self.__dict__[name] = f
            return f

    monkeypatch.setattr(GO.ctypes, "CDLL", FakeLib)
    for nm in ("set_skip_argtypes", "set_door_rows_argtypes", "set_grid_argtypes", "set_npeer_argtypes"):
        monkeypatch.setattr(GO, nm, lambda L: None)
    monkeypatch.setattr(GO, "_LIB", None)
    GO._LIBS.clear()
    a, b = GO.graph_lib(), GO.graph_lib(profile=CP.SM70)
    assert a is not b and "sm70" in b.path and "sm70" not in a.path
    assert GO.graph_lib() is a and GO.graph_lib("sm70") is b            # cached per key
    monkeypatch.setattr(PG, "check_abi", lambda L: None)
    for nm in ("set_prearm_argtypes", "set_cls_argtypes", "set_putgrid_argtypes"):
        monkeypatch.setattr(PG, nm, lambda L: None)
    monkeypatch.setattr(PG, "_LIB", None)
    PG._LIBS.clear()
    pa, pb = PG.peer_lib(), PG.peer_lib(CP.SM70)
    assert pa is a and pb is b and PG.peer_lib("sm70") is b            # the peer library is the graph library of ITS profile, one handle each
    GO._LIBS.clear()
    PG._LIBS.clear()


def test_mutant_a_build_that_ignores_the_profile_is_red(box, monkeypatch):
    orig = GO._profile_build
    monkeypatch.setattr(GO, "_profile_build", lambda profile: orig(None))
    with pytest.raises(AssertionError):
        test_sm70_takes_the_profiles_nvcc_and_gencode_from_the_same_sources(box)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# A-R1: the V100 peer has no build of its own; the build arguments of a card come from ONE place
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_v100_peer_has_no_build_of_its_own_and_loads_peer_lib_with_the_sm70_profile():
    import ast
    import pathlib

    from flliper.srt.layers.moe import formhp_v100_peer as VP

    src = pathlib.Path(VP.__file__).read_text()
    tree = ast.parse(src)
    defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "build_kernels" not in defs and not hasattr(VP, "build_kernels") and not hasattr(VP, "SOURCES")
    assert "-gencode" not in src and "compute_70" not in src and "libformhp_graph_kernels_sm70_" not in src
    init = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "PeerKernels")
    body = ast.unparse(init)
    assert "peer_lib(SM70)" in body and "import SM70" in body and "build_kernels" not in body


def test_make_args_is_the_one_source_sm70_takes_its_own_nvcc_variable_never_the_hosts(monkeypatch):
    monkeypatch.setenv("FLLIPER_NVCC", "/host/cuda13/bin/nvcc")
    monkeypatch.delenv("FLLIPER_V100_NVCC", raising=False)
    assert f"NVCC={SM70_NVCC}" in CP.SM70.make_args() and not any("cuda13" in a for a in CP.SM70.make_args())        # the host's compiler never builds sm_70
    assert GO._profile_build(CP.SM70)[1] == SM70_NVCC
    monkeypatch.setenv("FLLIPER_V100_NVCC", "/v100/cuda12/bin/nvcc")
    assert "NVCC=/v100/cuda12/bin/nvcc" in CP.SM70.make_args() and GO._profile_build(CP.SM70)[1] == "/v100/cuda12/bin/nvcc"
    assert "NVCC=/host/cuda13/bin/nvcc" in CP.SM86.make_args() and "NVCC=/host/cuda13/bin/nvcc" in CP.SM120.make_args()   # the profiles without a compiler of their own: FLLIPER_NVCC
    assert GO._profile_build(CP.SM86) == ("", "", "") and GO._profile_build(None) == ("", "", "")                           # ... which is the DEFAULT build (the Makefile reads the env itself)
    assert GO._profile_build(CP.SM70)[2] == CP.SM70.gencode and GO._profile_build("sm70") == GO._profile_build(CP.SM70)


def test_mutant_the_hosts_nvcc_overrides_the_sm70_compiler_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_NVCC", "/host/cuda13/bin/nvcc")
    monkeypatch.delenv("FLLIPER_V100_NVCC", raising=False)
    orig = CP.CardProfile.make_args

    def broken(self):
        import os

        out = []
        nvcc = os.environ.get("FLLIPER_NVCC") or self.nvcc
        if nvcc:
            out.append(f"NVCC={nvcc}")
        if self.gencode:
            out.append(f"ARCH={self.gencode}")
        return out

    monkeypatch.setattr(CP.CardProfile, "make_args", broken)
    with pytest.raises(AssertionError):
        test_make_args_is_the_one_source_sm70_takes_its_own_nvcc_variable_never_the_hosts(monkeypatch)
