# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12e (CPU only): a caller of ``graph_lib()`` that names no profile gets THIS PROCESS's kernel library (boot LA12B5d 8d4d933939:
``formhp_order_peer_run(rows 8) returned 209`` on both V100 member ranks = cudaErrorNoKernelImageForDevice: ``run_boot_probe`` / ``_log_readback_cost`` /
``CudaGraphKernels`` called ``graph_lib()`` = the default sm_86 + sm_120 build, whose SASS a V100 cannot run).

A real sm_70 launch cannot run on this box; what is pinned here is the choice of the library: the profile that reaches ``build_graph_library``. UNTESTED here: the
launch on the V100 itself (the cached ``libformhp_graph_kernels_sm70_<hash>.so`` in formhp-lib/graph is read, ``formhp_order_peer_run`` is exported by it).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_card_profile as CP
from flliper.srt import formhp_peer_graph as PG
from flliper.srt.layers.moe import formhp_graph_ops as GO
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Stop(Exception):
    pass


@pytest.fixture
def seen(monkeypatch):
    """build_graph_library stub: records the profile it is asked for and stops (no CDLL of a made-up path); the per-profile handle caches are emptied."""
    got = []

    def fake(force=False, profile=None, build=True):
        got.append(profile)
        raise _Stop

    monkeypatch.setattr(GO, "build_graph_library", fake)
    monkeypatch.setattr(GO, "_LIB", None)
    monkeypatch.setattr(GO, "_LIBS", {})
    return got


def test_a_v100_member_process_without_a_named_profile_gets_the_sm70_library(seen, monkeypatch):
    monkeypatch.setattr(PG, "process_build_profile", lambda: CP.SM70)
    with pytest.raises(_Stop):
        GO.graph_lib()
    assert len(seen) == 1 and getattr(seen[0], "name", None) == "sm70"


def test_a_3080_or_5090_or_cpu_process_keeps_the_default_build(seen, monkeypatch):
    monkeypatch.setattr(PG, "process_build_profile", lambda: None)
    with pytest.raises(_Stop):
        GO.graph_lib()
    assert seen == [None]


def test_a_named_profile_is_never_overridden_by_the_process(seen, monkeypatch):
    monkeypatch.setattr(PG, "process_build_profile", lambda: CP.SM70)
    with pytest.raises(_Stop):
        GO.graph_lib(profile="sm86")
    assert seen == ["sm86"]


def test_the_order_probe_and_the_readback_timing_ask_for_the_process_library(seen, monkeypatch):
    """The two sites of boot LA12B5d (formhp_peer_order.py run_boot_probe + _log_readback_cost) call ``graph_lib()`` without a profile -- through the same entry."""
    import inspect

    from flliper.srt.layers.moe import formhp_peer_order as PO

    src = inspect.getsource(PO)
    assert src.count("lib = graph_lib()") == 2          # the two sites; both end in graph_lib's own process resolution
    monkeypatch.setattr(PG, "process_build_profile", lambda: CP.SM70)
    with pytest.raises(_Stop):
        GO.graph_lib()
    assert getattr(seen[0], "name", None) == "sm70"


def test_the_sm70_library_of_the_current_sources_is_named_by_its_own_hash():
    """The cache name of the V100 library = profile key + source hash (the file the boot found cached must match the sources of this tree)."""
    k = GO._profile_build(CP.SM70)
    tag = GO._sources_tag(*k)
    assert k[0] == "sm70" and k[1].endswith("cuda-12.8/bin/nvcc") and "compute_70" in k[2] and len(tag) == 16
    assert tag != GO._sources_tag()                       # never the default library's name


def test_each_process_logs_once_which_graph_library_it_resolved(monkeypatch, caplog):
    """Review A3 (LA12B5e): ``FORMHP-GRAPH-LIB pid=.. profile=.. so=..`` on the first load of a library in this process (profile + .so name)."""
    import logging
    import os

    monkeypatch.setattr(PG, "process_build_profile", lambda: CP.SM70)
    monkeypatch.setattr(GO, "build_graph_library", lambda force=False, profile=None, build=True: "/nonexistent/libformhp_graph_kernels_sm70_deadbeef.so")
    monkeypatch.setattr(GO.ctypes, "CDLL", lambda path: type("L", (), {})())    # a library without the ABI symbol: the load stops right after the log line
    monkeypatch.setattr(GO, "_LIB", None)
    monkeypatch.setattr(GO, "_LIBS", {})
    with caplog.at_level(logging.INFO, logger="flliper.formhp.graph"):
        with pytest.raises(AttributeError):
            GO.graph_lib()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-GRAPH-LIB")]
    assert len(lines) == 1 and f"pid={os.getpid()}" in lines[0] and "profile=sm70" in lines[0] and "libformhp_graph_kernels_sm70_deadbeef.so" in lines[0]
