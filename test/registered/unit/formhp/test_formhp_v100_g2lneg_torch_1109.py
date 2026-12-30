# SPDX-License-Identifier: Apache-2.0
"""v100-g2l-neg-1109 (commit 2): the torch chains of the V100 expert forms (eager / fallback / prefill paths) map a routed id through g2l. An id < 0
(adaptive-K masked verify rows) went unguarded into ``g2l.index_select``. Now the mask comes before the index: id < 0 = foreign (-1). CPU only.

Measured on the CPU (torch of the rig venv): ``Tensor.index_select`` does NOT wrap a negative index like ``tensor[-1]`` -- it raises ``IndexError``
(on CUDA that is a device-side assert, i.e. a dead context), so the unguarded torch chains were not a silent wrong read but a crash on the first -1 id
that reaches an eager / fallback / prefill path. Either way: mask first.
"""
from __future__ import annotations

import importlib
import inspect
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MODS = ["formhp_v100_experts", "formhp_v100_experts_int4", "formhp_v100_experts_gguf", "formhp_v100_experts_tm"]
E = 12
LAST_SLOT = 6   # g2l[E-1]: a valid slot, to prove id E-1 itself still maps and -1 does not


def _mod(name):
    return importlib.import_module(f"flliper.srt.layers.moe.{name}")


def _g2l():
    g = torch.full((E,), -1, dtype=torch.int32)
    g[2], g[5], g[E - 1] = 0, 1, LAST_SLOT
    return g


@pytest.mark.parametrize("name", MODS)
def test_local_slots_negative_id_is_foreign_not_the_last_expert(name):
    f = _mod(name)._local_slots
    ids = torch.tensor([[2, -1, 5, E - 1], [-1, -1, 3, 0]], dtype=torch.int32)
    out = f(_g2l(), ids)
    assert out.tolist() == [0, -1, 1, LAST_SLOT, -1, -1, -1, -1]
    assert out.dtype == torch.int32


@pytest.mark.parametrize("name", MODS)
def test_mutant_plain_index_select_is_caught(name):
    """The old expression (mutant) cannot take a -1 id (IndexError on CPU, device assert on CUDA); the guarded helper returns -1 (foreign)."""
    ids = torch.tensor([[2, -1]], dtype=torch.int32)
    with pytest.raises(IndexError):
        _g2l().index_select(0, ids.reshape(-1).long())          # the defect, reproduced
    assert _mod(name)._local_slots(_g2l(), ids).tolist() == [0, -1]


def test_ref_route_treats_negative_ids_as_foreign():
    R = _mod("formhp_v100_route")
    ids = torch.tensor([2, -1, 5, -1], dtype=torch.int32)
    sidx, skey, offs = R._ref_route(ids, _g2l(), 4)
    assert offs[-1].item() == 2 and sorted(sidx[:2].tolist()) == [0, 2]   # only the two real lanes are valid; the -1 lanes sort behind


def test_gguf_lanes_negative_id_has_zero_weight():
    G = _mod("formhp_v100_experts_gguf").V100ExpertsGguf
    o = G.__new__(G)
    o.K, o.g2l, o.li = 4, _g2l()[None], {0: 0}
    ids = torch.tensor([[2, -1, 5, -1]], dtype=torch.int32)
    w = torch.ones(1, 4)
    lid, weff = G._lanes(o, 0, ids, w)
    assert weff.tolist() == [[1.0, 0.0, 1.0, 0.0]]
    assert lid.tolist() == [[0, 0, 1, 0]]


@pytest.mark.parametrize("name", MODS)
def test_no_unguarded_g2l_index_select_is_left(name):
    src = inspect.getsource(_mod(name))
    assert not re.search(r"g2l[^\n]*\.index_select\(0, [^\n]*ids", src), "an unguarded g2l index_select is back"
    assert "_local_slots(" in src
    helper = inspect.getsource(_mod(name)._local_slots)
    assert "torch.where(i >= 0, g2l_row.index_select(0, i.clamp(min=0)), -1)" in helper
