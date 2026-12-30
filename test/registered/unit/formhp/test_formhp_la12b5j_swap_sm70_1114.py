# SPDX-License-Identifier: Apache-2.0
"""LA12B5i5 (boot LA12B5i4 D log TP3 + TP4): ``FORMHP-SWAPCPP FALLBACK python ... small-op kernel launch: no kernel image is available for execution on the device``.

The swap engine's CUDA library was built with the Makefile's default ARCH (sm_86 + sm_120) in a V100 member process -> no SASS for sm_70, the self-test failed, the rank fell back to the
Python copy path. The fix is the one formhp_pfcpp already has: the library is built FOR THIS PROCESS'S CARD (the card profile's nvcc + gencode via ``CardProfile.make_args`` and the cache name
``_<profile>``); a profile with the Makefile's defaults (sm86 / sm120) keeps name and arguments byte for byte. CPU only (the build is faked), plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PF  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as SE  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def fake_build(monkeypatch, tmp_path):
    calls = []

    def run(args, capture_output=True, text=True):
        calls.append(list(args))
        out = [a for a in args if a.endswith(".tmp")][-1]
        open(out, "w").write("so")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(PF, "_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(SE.subprocess, "run", run)
    monkeypatch.setattr(SE.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setenv("NVCC", "/usr/local/cuda-13/bin/nvcc")
    for k in ("FLLIPER_V100_NVCC", "FLLIPER_NVCC"):
        monkeypatch.delenv(k, raising=False)
    return calls


def test_a_v100_process_builds_the_swap_engine_for_sm70_with_the_v100_toolchain(monkeypatch, fake_build):
    monkeypatch.setattr(PF, "_build_profile", lambda: CP.SM70)
    so = SE.build_library("cuda")
    cmd = fake_build[0]
    assert "NVCC=/usr/local/cuda-12.8/bin/nvcc" in cmd and cmd.index("NVCC=/usr/local/cuda-12.8/bin/nvcc") > cmd.index("NVCC=/usr/local/cuda-13/bin/nvcc")   # the profile's compiler wins in make
    assert any(a.startswith("ARCH=") and "compute_70,code=sm_70" in a for a in cmd)
    assert os.path.basename(so).startswith("libformhp_swap_engine_") and so.endswith("_sm70.so")


def test_a_3080_or_5090_process_builds_exactly_as_before(monkeypatch, fake_build):
    for prof in (None, CP.SM86, CP.SM120):
        fake_build.clear()
        monkeypatch.setattr(PF, "_build_profile", lambda p=prof: p)
        so = SE.build_library("cuda", force=True)
        cmd = fake_build[0]
        assert not any(a.startswith("ARCH=") for a in cmd) and "NVCC=/usr/local/cuda-12.8/bin/nvcc" not in cmd
        assert not so.endswith("_sm70.so")


def test_the_sm70_and_default_libraries_never_share_a_cache_file(monkeypatch, fake_build):
    monkeypatch.setattr(PF, "_build_profile", lambda: CP.SM70)
    a = SE.build_library("cuda")
    monkeypatch.setattr(PF, "_build_profile", lambda: None)
    b = SE.build_library("cuda")
    assert a != b and a.endswith("_sm70.so") and not b.endswith("_sm70.so")


def test_the_cpu_library_is_never_built_with_a_card_profile(monkeypatch, fake_build):
    monkeypatch.setattr(PF, "_build_profile", lambda: CP.SM70)
    so = SE.build_library("cpu")
    assert not any(a.startswith("ARCH=") or a.startswith("NVCC=") for a in fake_build[0]) and not so.endswith("_sm70.so")


def test_the_makefile_swap_target_takes_its_arch_from_the_arch_variable():
    lines = (pathlib.Path(SE.__file__).parent / "formhp_csrc" / "Makefile").read_text().splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("$(SWAP_SO):"))
    assert "$(ARCH)" in lines[i + 1] and "formhp_swap_engine.cpp" not in lines[i + 1] or "$<" in lines[i + 1]    # the profile's ARCH= reaches the compile line
    assert "$(ARCH)" in lines[i + 1]


# ---------------------------------------------------------------------------------------------------------------- mutant
def test_mutant_profile_arguments_dropped_is_caught(monkeypatch, fake_build):
    path = pathlib.Path(SE.__file__)
    src = path.read_text()
    old = "        args += extra   # the card profile's NVCC= / ARCH= (the later NVCC= wins in make)\n"
    assert src.count(old) == 1
    spec = importlib.util.spec_from_loader("_mutant_swap_sm70", loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules["_mutant_swap_sm70"] = m
    exec(compile(src.replace(old, ""), str(path), "exec"), m.__dict__)
    monkeypatch.setattr(PF, "_build_profile", lambda: CP.SM70)
    m.subprocess.run = SE.subprocess.run
    m.build_library("cuda", force=True)
    with pytest.raises(AssertionError):
        assert any(a.startswith("ARCH=") and "compute_70" in a for a in fake_build[-1])    # the mutant builds sm_86 + sm_120 only: exactly the boot's defect
