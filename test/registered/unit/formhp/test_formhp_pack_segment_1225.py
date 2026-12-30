# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (FORMHP-EXPANDABLE, the fixed segments of the boot): a start may ask torch for smaller segments for requests of 1 to 10 MiB. That size holds while segments are fixed ones; the growing segments of the
passes keep torch's own, and the log says what was really cut."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_expandable as FX
from flliper.srt import formhp_pool_census as pc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MIB, NEW, OLD = 1 << 20, "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"
TWELVE = "large_segment_size_mb:12"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    FX.reset_for_tests()
    pc.reset_for_tests()
    for k in (FX.ENV, NEW, OLD):
        monkeypatch.delenv(k, raising=False)
    yield
    FX.reset_for_tests()
    pc.reset_for_tests()


@pytest.mark.parametrize("env, size", [({}, 20), ({NEW: ""}, 20), ({NEW: TWELVE}, 12), ({OLD: TWELVE}, 12), ({NEW: "expandable_segments:False, large_segment_size_mb:16"}, 16),
                                       ({OLD: "large_segment_size_mb:14", NEW: TWELVE}, 12), ({OLD: TWELVE, NEW: "max_split_size_mb:64"}, 12), ({NEW: "large_segment_size_mb:x"}, 20)])
def test_the_size_the_start_asked_for(env, size):
    assert FX.pack_mib(env) == size


def test_it_holds_for_fixed_segments_alone():
    assert FX.settings(True, 12) == "expandable_segments:True,large_segment_size_mb:20" and FX.settings(False, 12) == "expandable_segments:False,large_segment_size_mb:12"
    assert FX.settings(True, 20) == "expandable_segments:True" and FX.settings(False, 20) == "expandable_segments:False", "nobody asked: the two words torch was told before"


@pytest.mark.parametrize("conf, on, off", [(None, "expandable_segments:True", "expandable_segments:False"),
                                           (TWELVE, "expandable_segments:True,large_segment_size_mb:20", "expandable_segments:False,large_segment_size_mb:12")])
def test_the_boot_s_end_and_a_later_saver_region(monkeypatch, conf, on, off):
    told = []
    if conf:
        monkeypatch.setenv(NEW, conf)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", told.append)
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, memory_snapshot=lambda: []), device=lambda *a: "dev")
    assert FX.activate_after_boot("dev", probes=[], torch_mod=fake) is True and told == [on]
    with FX.suspended():
        assert told == [on, off]
    assert told == [on, off, on]


def test_a_failing_probe_leaves_the_size_of_the_start(monkeypatch):
    told = []
    monkeypatch.setenv(NEW, TWELVE)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", told.append)

    def bad(t, d):
        raise RuntimeError("no")

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 0), device=lambda *a: "dev")
    assert FX.activate_after_boot("dev", probes=[("ipc", bad)], torch_mod=fake) is False and told[-1] == "expandable_segments:False,large_segment_size_mb:12"


@pytest.mark.parametrize("env, ok, says", [({NEW: TWELVE}, True, ""), ({OLD: TWELVE}, True, ""), ({NEW: "large_segment_size_mbb:12"}, False, "Unrecognized key"), ({NEW: "large_segment_size_mb:10"}, False, "must be > 10")])
def test_this_torch_takes_what_it_is_told_and_names_a_slip(env, ok, says):
    """The real parser, in a process of its own (no card): the start's variable, then both words of :func:`settings`."""
    code = ("import torch\nfrom flliper.srt import formhp_expandable as FX\n"
            "for on in (True, False, True):\n    torch._C._accelerator_setAllocatorSettings(FX.settings(on))\nprint('taken')\n")
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}, capture_output=True, text=True, timeout=300)
    assert ("taken" in r.stdout, says in r.stderr) == (ok, True), r.stderr[-400:]


def _seg(mib, live, **kw):
    blocks = [{"size": n * MIB, "state": "active_allocated"} for n in live] + [{"size": (mib - sum(live)) * MIB, "state": "inactive"}]
    return dict({"segment_pool_id": (0, 0), "total_size": mib * MIB, "active_size": sum(live) * MIB, "allocated_size": sum(live) * MIB, "stream": 1, "device": 0, "is_expandable": False, "blocks": blocks}, **kw)


def test_what_was_really_cut_is_counted(caplog, monkeypatch):
    segs = [_seg(12, [5]), _seg(12, [3, 4], segment_pool_id=(0, 3)), _seg(20, [2]), _seg(12, []), _seg(14, [13]), _seg(2, [1]), _seg(40, [5]), _seg(12, [5], is_expandable=True), _seg(12, [5], device=1)]
    assert FX.packed(segs, 0) == {12: 2, 20: 1}, "not the whole ones, not one request's own, not the small or the growing ones, not another card's"
    monkeypatch.setenv(NEW, TWELVE)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: None)
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, memory_snapshot=lambda: segs))
    with caplog.at_level(logging.INFO):
        assert FX.activate_after_boot(types.SimpleNamespace(index=0), probes=[], torch_mod=fake) is True
    line = [m for m in caplog.messages if " PACKED " in m]
    assert len(line) == 1 and "2 fixed segments of 12 MiB, 1 fixed segments of 20 MiB (asked for: 12 MiB, large_segment_size_mb); a growing segment is mapped 20 MiB at a time" in line[0]


def test_the_census_knows_the_size(monkeypatch):
    segs = [_seg(12, [5]), _seg(12, [3, 4]), _seg(20, [2])]
    h = pc.holes(segs, 0)
    assert {k: v[0] for k, v in h["kinds"].items()} == {"pack": 1, "own": 2} and "of 20 MiB (requests of 1 to 10): 1" in pc.holes_text(h) and "at 12 instead of 20 MiB" in pc.holes_text(h)
    monkeypatch.setenv(NEW, TWELVE)
    h = pc.holes(segs, 0)
    text = pc.holes_text(h)
    assert {k: v[0] for k, v in h["kinds"].items()} == {"pack": 2, "own": 1} and "of 12 MiB (requests of 1 to 10): 2 with 12 live and 12 free" in text and "instead of" not in text and h["less"] == 0
    monkeypatch.setenv(NEW, "large_segment_size_mb:16")
    h = pc.holes([_seg(16, [5]), _seg(16, [6])], 0)
    assert h["less"] == 2 * 16 * MIB - 12 * MIB and "at 12 instead of 16 MiB the packed ones would take 20 less" in pc.holes_text(h)
