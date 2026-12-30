# SPDX-License-Identifier: Apache-2.0
"""FORMHP-EXPANDABLE, "takes effect". Boots switched the setting off again: "a fresh 32 MiB block sits in a fixed segment". It was no fresh one: the boot had left a free block of
that size on the stream the probe asked on, and torch gives a stream its own free blocks before it cuts a segment.

The allocator is a model of torch's rule for that: free blocks by stream, fixed segments stay, new ones follow the setting."""
from __future__ import annotations

import contextlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_expandable as fx
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
MIB = 1 << 20


class Torch:
    uint8 = "uint8"

    def __init__(self, cached, works=True):
        self.works, self.on, self.at, self.made = works, False, 0, 0
        self.segments = [{"address": MIB * 1000 * (i + 1), "total_size": n * MIB, "stream": 0, "is_expandable": False, "free": n * MIB} for i, n in enumerate(cached)]
        self.cuda = types.SimpleNamespace(Stream=self._stream, stream=self._on, memory_snapshot=lambda: [dict(s) for s in self.segments])

    def _stream(self, device=None):
        self.made += 1
        return self.made

    @contextlib.contextmanager
    def _on(self, st):
        before, self.at = self.at, st
        yield
        self.at = before

    def empty(self, n, dtype=None, device=None):
        seg = next((s for s in self.segments if s["stream"] == self.at and s["free"] >= n), None)
        if seg is None:
            seg = {"address": MIB * 100_000 * (len(self.segments) + 1), "total_size": n, "stream": self.at, "is_expandable": self.on and self.works, "free": n}
            self.segments.append(seg)
        seg["free"] -= n
        return types.SimpleNamespace(data_ptr=lambda: seg["address"])


@pytest.mark.parametrize("cached", [(), (20,), (114,), (64, 200)])
def test_what_the_boot_left_free_says_nothing_about_the_setting(cached):
    t = Torch(cached)
    t.on = True
    assert fx._probe_takes_effect(t, "cuda:0") is None and t.at == 0


def test_a_setting_that_does_nothing_is_still_found():
    t = Torch((114,), works=False)
    t.on = True
    with pytest.raises(RuntimeError, match="did not take effect"):
        fx._probe_takes_effect(t, "cuda:0")
