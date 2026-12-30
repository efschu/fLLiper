# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12d (CPU only): a 1Cat extension library is never loaded into a torch op namespace that is already registered (boot LA12B5c dce23d6aed: ``terminate called after throwing an
instance of 'c10::Error' / Only a single TORCH_LIBRARY can be used to register the namespace _C`` from ``dlopen`` of vllm/_C.abi3.so inside flliper::scheduler_TP3, D-Log ..._dce23d6aed_1114_070703.D.log Z.719/776).

A real .so with a TORCH_LIBRARY(_C) cannot be built on this box (no sm70, no 1Cat tree); the dlopen is therefore pinned by its OBSERVABLE consequence: with the namespace registered the path (which does not exist) is never
opened -- a load attempt would raise OSError. UNTESTED here: the real library on the V100 (that the registered ``_C`` of the clone venv is the 1Cat build with the nvfp4 sm70 ops: UNBELEGT).
"""
from __future__ import annotations

import os
import pathlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_v100_experts as vx
from flliper.srt.layers.moe import formhp_v100_extload as xl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

NS = "flliper_extload_probe_1114"
_KEEP = []


@pytest.fixture(autouse=True)
def _clean():
    xl.reset_for_tests()
    yield
    xl.reset_for_tests()


@pytest.fixture(scope="module")
def registered_ns():
    lib = torch.library.Library(NS, "DEF")
    lib.define("probe_op(Tensor x) -> Tensor")
    _KEEP.append(lib)
    return NS


def test_a_namespace_that_exists_is_seen(registered_ns):
    assert xl.namespace_registered(registered_ns) is True
    assert xl.namespace_registered("flliper_no_such_namespace_1114") is False


def test_a_registered_namespace_is_never_dlopened(registered_ns, tmp_path):
    ghost = str(tmp_path / f"{NS}.abi3.so")        # does not exist: a load attempt raises
    assert xl.load_ext_library(ghost, registered_ns) == "namespace-registered"
    assert xl.load_ext_library(ghost, registered_ns) == "already", "the second call for the same path is a no-op"


def test_a_free_namespace_is_loaded_as_before(tmp_path):
    ghost = str(tmp_path / "flliper_free_ns_1114.abi3.so")
    with pytest.raises(Exception) as ei:           # the plain torch.ops.load_library of a missing file
        xl.load_ext_library(ghost, "flliper_free_ns_1114")
    assert "flliper_free_ns_1114" in str(ei.value) or "No such file" in str(ei.value) or isinstance(ei.value, OSError)


def test_the_default_namespace_is_the_library_name(registered_ns, tmp_path):
    assert xl.load_ext_library(str(tmp_path / f"{NS}.abi3.so")) == "namespace-registered"


def test_load_1cat_ops_over_a_registered_namespace_does_not_dlopen_and_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(xl, "namespace_registered", lambda ns: True)
    with pytest.raises(vx.V100ExpertsError) as ei:
        vx.load_1cat_ops(str(tmp_path))            # an empty dir: a load attempt would raise OSError, not V100ExpertsError
    msg = str(ei.value)
    assert "lacks" in msg and "already registered in this process" in msg and "NOT loaded again" in msg


def test_load_1cat_ops_with_a_free_namespace_still_loads_and_fails_by_the_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(xl, "namespace_registered", lambda ns: False)
    with pytest.raises(OSError):
        vx.load_1cat_ops(str(tmp_path))


def test_every_1cat_loader_goes_through_the_guard():
    root = pathlib.Path(vx.__file__).parent
    for fn in ("formhp_v100_experts.py", "formhp_v100_experts_tm.py", "formhp_v100_experts_int4.py", "formhp_v100_experts_gguf.py"):
        src = (root / fn).read_text()
        assert "torch.ops.load_library(os.path" not in src, f"{fn}: a direct torch.ops.load_library of a 1Cat .so bypasses the namespace guard"
        assert "load_ext_library(os.path.join(so_dir" in src
