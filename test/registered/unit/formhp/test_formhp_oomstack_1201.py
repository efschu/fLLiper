# SPDX-License-Identifier: Apache-2.0
"""formhp-oomstack-1201 (435): the allocation's call path beside a VRAMLEDGER OOM line (Z1E60-Z1E62: "tried 642 MiB" with no way to name the asker)."""

from __future__ import annotations

import pytest

from flliper.srt import formhp_vram_ledger as VL


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(VL.OOM_STACK_ENV, raising=False)
    VL._OOM_STACK.update(n=0, sizes={})
    yield
    VL._OOM_STACK.update(n=0, sizes={})


def _asker_of_the_block(out):
    return VL.oom_stack_line(642 << 20, out.append)


def test_the_line_names_the_asking_function_innermost_first_and_not_the_ledger_itself():
    out = []
    line = _asker_of_the_block(out)
    assert out == [line] and "OOM-STACK tried 642 MiB" in line
    path = line.split("innermost first): ", 1)[1]
    assert path.startswith("test_formhp_oomstack_1201.py:") and "_asker_of_the_block" in path.split(" < ")[0]
    assert "formhp_vram_ledger.py" not in path


def test_a_size_is_named_twice_at_most_and_the_boot_twelve_lines(monkeypatch):
    out = []
    assert all(VL.oom_stack_line(642 << 20, out.append) for _ in range(2))
    assert VL.oom_stack_line(642 << 20, out.append) is None and len(out) == 2
    for mib in range(1, 40):
        VL.oom_stack_line(mib << 20, out.append)
    assert len(out) == VL.OOM_STACK_MAX
    monkeypatch.setenv(VL.OOM_STACK_ENV, "0")
    VL._OOM_STACK.update(n=0, sizes={})
    assert VL.oom_stack_line(7 << 20, out.append) is None


def test_a_broken_emitter_never_raises_into_the_allocator():
    def boom(_line):
        raise RuntimeError("x")

    assert VL.oom_stack_line(5 << 20, boom) is None
