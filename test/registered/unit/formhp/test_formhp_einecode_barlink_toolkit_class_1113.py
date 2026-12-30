# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode barlink BAR1 extension per TOOLKIT CLASS (13.11.2026, boot LA4: "barlink-BAR1: rank 0 failed to build 'barlink_bar1_ext_cuda_70_86_120' ... nvcc fatal: Unsupported gpu
architecture 'compute_70'", 8 times, then "Scheduler hit an exception").

Cause (Datei:Zeile): ``barlink_device._resolve_build_arches`` (barlink_device.py:682 before the fix) unions the architectures of EVERY rank of the group, ``barlink_bar1_ext.load_collective_ext`` (:2423) names
the extension after that union (:2435 ``barlink_bar1_ext_cuda_70_86_120``) and ``build_once_per_group`` (:91, ``builder = 0``) lets the HOST rank (CUDA 13: no Volta) build it for all of them. With the V100 as
world members the union holds sm_70. Fix: the union is taken within one toolkit class (Volta = CUDA 12.8 / the rest = CUDA 13), the name and cache follow (host ``_cuda_86_120`` as before, V100
``_cuda_70``), and ``build_once_per_group`` has one builder per class. A world without Volta is byte-identical (one class, builder 0, the old names).
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch.distributed as dist  # noqa: E402

from flliper.srt.distributed.device_communicators import barlink_bar1_ext as ext  # noqa: E402
from flliper.srt.distributed.device_communicators import barlink_device as dev  # noqa: E402

WORLD = [[("cuda", "12.0")], [("cuda", "8.6")], [("cuda", "8.6")], [("cuda", "7.0")], [("cuda", "7.0")]]


def _fake_group(monkeypatch, parts, rank, local):
    monkeypatch.setattr(dev, "_local_vendor", lambda: "cuda")
    monkeypatch.setattr(dev, "_local_arches", lambda v: [a for _v, a in local])
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: len(parts))
    monkeypatch.setattr(dist, "get_rank", lambda g=None: rank)

    def gather(out, obj, group=None):
        out[:] = [list(p) for p in parts]

    monkeypatch.setattr(dist, "all_gather_object", gather)


def test_the_union_is_taken_within_the_toolkit_class(monkeypatch):
    _fake_group(monkeypatch, WORLD, 0, [("cuda", "12.0")])
    assert dev._resolve_build_arches(object()) == {"cuda": ["8.6", "12.0"]}, "the host (CUDA 13) never sees sm_70: the name stays barlink_bar1_ext_cuda_86_120"
    _fake_group(monkeypatch, WORLD, 3, [("cuda", "7.0")])
    assert dev._resolve_build_arches(object()) == {"cuda": ["7.0"]}, "the V100 builds for its own card with its own toolkit: barlink_bar1_ext_cuda_70"
    _fake_group(monkeypatch, WORLD, 1, [("cuda", "8.6")])
    assert dev._resolve_build_arches(object()) == {"cuda": ["8.6", "12.0"]}


def test_the_names_the_collective_extension_would_get(monkeypatch):
    def name_for(rank, local):
        _fake_group(monkeypatch, WORLD, rank, local)
        arches = dev._resolve_build_arches(object())["cuda"]
        return "barlink_bar1_ext_cuda_" + "_".join(a.replace(".", "") for a in arches)

    assert name_for(0, [("cuda", "12.0")]) == "barlink_bar1_ext_cuda_86_120" and name_for(3, [("cuda", "7.0")]) == "barlink_bar1_ext_cuda_70"


def test_one_builder_per_class_and_the_old_single_builder_without_volta(monkeypatch):
    _fake_group(monkeypatch, WORLD, 0, [("cuda", "12.0")])
    assert dev._builder_ranks(object()) == frozenset({0, 3})
    no_volta = WORLD[:3]
    _fake_group(monkeypatch, no_volta, 0, [("cuda", "12.0")])
    assert dev._builder_ranks(object()) == frozenset({0}) and dev._resolve_build_arches(object()) == {"cuda": ["8.6", "12.0"]}, "a world of today's three cards: nothing changes"


def test_the_switch_off_is_the_old_union_and_the_old_builder(monkeypatch):
    monkeypatch.setenv(dev.ENV_PER_TOOLKIT, "0")
    _fake_group(monkeypatch, WORLD, 0, [("cuda", "12.0")])
    assert dev._resolve_build_arches(object()) == {"cuda": ["7.0", "8.6", "12.0"]} and dev._builder_ranks(object()) == frozenset({0})


@pytest.mark.parametrize("rank,local,builds_before_barrier", [(0, [("cuda", "12.0")], True), (3, [("cuda", "7.0")], True), (1, [("cuda", "8.6")], False), (4, [("cuda", "7.0")], False)])
def test_build_once_per_group_builds_on_the_first_rank_of_each_class_only(monkeypatch, rank, local, builds_before_barrier):
    from flliper.srt.distributed.device_communicators import barlink_liveness as live
    from flliper.srt.utils import jit_cold_build as jcb
    import contextlib

    _fake_group(monkeypatch, WORLD, rank, local)
    events = []
    monkeypatch.setattr(live, "bounded_barrier", lambda g, what: events.append("barrier"))
    monkeypatch.setattr(jcb, "cold_build_window", lambda what: contextlib.nullcontext())
    monkeypatch.setenv(ext.ENV_GROUPED_BUILD, "1")
    # all_gather_object is also the verdict exchange: it must see the failure strings; reuse the fake for classes, then a verdict gather
    calls = {"n": 0}

    def gather(out, obj, group=None):
        calls["n"] += 1
        if isinstance(obj, str):
            out[:] = [""] * len(out)
        else:
            out[:] = [list(p) for p in WORLD]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    res = ext.build_once_per_group(object(), "x", lambda: events.append("build") or "ext")
    assert res == "ext"
    assert events == (["build", "barrier"] if builds_before_barrier else ["barrier", "build"]), events


def test_build_once_per_group_without_volta_builds_on_rank_zero_only(monkeypatch):
    from flliper.srt.distributed.device_communicators import barlink_liveness as live
    from flliper.srt.utils import jit_cold_build as jcb
    import contextlib

    for rank, before in ((0, True), (2, False)):
        parts = WORLD[:3]
        _fake_group(monkeypatch, parts, rank, parts[rank])
        events = []
        monkeypatch.setattr(live, "bounded_barrier", lambda g, what: events.append("barrier"))
        monkeypatch.setattr(jcb, "cold_build_window", lambda what: contextlib.nullcontext())
        monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [""] * len(out) if isinstance(obj, str) else [list(p) for p in parts]))
        ext.build_once_per_group(object(), "x", lambda: events.append("build") or "e")
        assert events == (["build", "barrier"] if before else ["barrier", "build"])


def test_a_failed_class_builder_stops_the_whole_group_by_name(monkeypatch):
    from flliper.srt.distributed.device_communicators import barlink_liveness as live
    from flliper.srt.utils import jit_cold_build as jcb
    import contextlib

    _fake_group(monkeypatch, WORLD, 3, [("cuda", "7.0")])
    monkeypatch.setattr(live, "bounded_barrier", lambda g, what: None)
    monkeypatch.setattr(jcb, "cold_build_window", lambda what: contextlib.nullcontext())

    def gather(out, obj, group=None):
        out[:] = ["", "", "", obj, ""] if isinstance(obj, str) else [list(p) for p in WORLD]

    monkeypatch.setattr(dist, "all_gather_object", gather)

    def boom():
        raise RuntimeError("nvcc fatal: Unsupported gpu architecture 'compute_70'")

    with pytest.raises(RuntimeError, match="rank 3: RuntimeError: nvcc fatal"):
        ext.build_once_per_group(object(), "barlink_bar1_ext_cuda_70", boom)


def test_the_other_two_extensions_name_themselves_after_the_same_class_union():
    base = os.path.join(os.path.dirname(dev.__file__))
    for f in ("barlink_bar1_pipe_ext.py", "barlink_host.py"):
        t = open(os.path.join(base, f)).read()
        assert "_resolve_build_arches(cpu_group)" in t, f"{f} takes the (now per-class) union from the one resolver"


#: nemochonk-1220 (v100): the image's TORCH_CUDA_ARCH_LIST (flliper:0.1.0-nc1-cu130 and the Qwen images alike) -- what _local_arches returns on a rank of the server's
#: own interpreter; the V100 member runs with env -i (no list) and reports its card (7.0)
IMAGE_LIST = [("cuda", a) for a in ("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0")]


def test_turing_in_the_images_arch_list_is_no_volta_and_keeps_the_v100_out_of_the_cuda13_build(monkeypatch):
    """Boot 20.12.2026 (Mistral, V100 members): the 3080 built barlink_host_ext_cuda_70_75_80_86_89_90_100_120 and CUDA 13 failed on compute_70 -- 7.5 counted
    as Volta, so the rank's own classes held Volta and the V100's 7.0 passed the per-class filter."""
    world = [IMAGE_LIST, IMAGE_LIST, IMAGE_LIST, [("cuda", "7.0")], [("cuda", "7.0")]]
    assert dev._arch_class("cuda", "7.5") == "cuda" and dev._arch_class("cuda", "7.0") == "cuda-volta" and dev._arch_class("cuda", "7.2") == "cuda-volta"
    assert dev._arch_class("cuda", "6.1") == "cuda-volta" and dev._arch_class("cuda", "8.6") == "cuda" and dev._arch_class("cuda", "12.0") == "cuda"
    _fake_group(monkeypatch, world, 1, IMAGE_LIST)
    assert dev._resolve_build_arches(object()) == {"cuda": ["7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"]}, \
        "the 3080 builds what it built on three cards (barlink_host_ext_cuda_75_80_86_89_90_100_120: the cached one), never compute_70"
    _fake_group(monkeypatch, world, 3, [("cuda", "7.0")])
    assert dev._resolve_build_arches(object()) == {"cuda": ["7.0"]}
    _fake_group(monkeypatch, world, 0, IMAGE_LIST)
    assert dev._builder_ranks(object()) == frozenset({0, 3})
