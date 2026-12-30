"""How the thread blocks of a Marlin expert call bring their parts together where nobody says so (27.12.2026).

Until then the hardware decided: atomically for fp16, and for bf16 from compute capability 9 on -- on a machine with an RTX 5090 and two RTX 3080
that is the 5090 alone. The models that passed their runs had FLLIPER_MOE_MARLIN_ATOMIC_ADD=0 or MXFP4 experts, which never take that path; a
start without the switch got a path no accepted run speaks for. Now it is the reduce under the lock on every card, "1" still asks for the other."""

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_scratch as ps  # noqa: E402
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_moe_lean_fmt_1031 import D_FP8C, D_I8, D_MX, H, _both, _grouped_arena, _inputs, rec  # noqa: E402,F401

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NAME = "FLLIPER_MOE_MARLIN_ATOMIC_ADD"
CARDS = [(8, 6), (9, 0), (12, 0)]


@pytest.fixture
def start(monkeypatch):
    """A process that has not read the switch yet, on a card of the given capability."""

    def go(value, capability):
        monkeypatch.setitem(fm._ATOMIC_ADD, "mode", None)
        monkeypatch.setitem(fm._ATOMIC_LOGGED, "done", False)
        monkeypatch.setattr(fm, "_is_cuda", True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        monkeypatch.delenv(NAME, raising=False) if value is None else monkeypatch.setenv(NAME, value)

    return go


@pytest.mark.parametrize("capability", CARDS)
@pytest.mark.parametrize("value,atomic,source", [(None, False, "default"), ("0", False, "env"), ("1", True, "env")])
def test_the_branch_and_who_chose_it(start, caplog, capability, value, atomic, source):
    start(value, capability)
    with caplog.at_level(logging.INFO, logger=fm.__name__):
        assert fm.marlin_use_atomic_add("cuda:0", False) is atomic
    assert f"use_atomic_add={atomic} source={source} capability={capability}" in caplog.text
    assert fm.marlin_use_atomic_add("cuda:0", True) is False                      # MXFP4 experts: never, whatever the switch says


def test_the_switch_is_a_declared_one(start):
    start(None, (12, 0))
    assert envs.FLLIPER_MOE_MARLIN_ATOMIC_ADD.get() is False


@pytest.mark.parametrize("d", [D_I8, D_FP8C, D_MX], ids=lambda d: d.key)
@pytest.mark.parametrize("value", [None, "1"])
def test_both_ways_into_the_kernel_follow_it(rec, start, d, value):  # noqa: F811
    """bf16 on capability 12: the case the hardware's rule made atomic. The long chain and the lean one hand both GEMMs the same answer."""
    start(value, (12, 0))
    old, new = _both(rec, _grouped_arena(d), *_inputs(H))
    want = value == "1" and d is not D_MX
    for gemms, _types in (old, new):
        assert [words["use_atomic_add"] for _tensors, words in gemms] == [want, want]


@pytest.mark.parametrize("value", [None, "1"])
def test_the_held_buffers_are_sized_for_the_branch_the_call_takes(start, monkeypatch, value):
    """The activation in the first GEMM's epilogue needs the reduce under the lock; with it the first buffer is smaller. Whoever holds the buffers ahead asks the same question as the call."""
    start(value, (12, 0))
    monkeypatch.delenv("FLLIPER_ML5_MARLIN_ACT", raising=False)
    monkeypatch.setattr("flliper.srt.expfmt.entry.current_kernel_words", lambda: {"is_gated": False, "activation": "clamped_relu2", "clamp_limit": 16.0})
    scale = torch.empty(1, dtype=torch.bfloat16)
    experts = types.SimpleNamespace(arenas=types.SimpleNamespace(blocks={0: types.SimpleNamespace(s13=scale, s2=scale, z13=None, z2=None)}))
    monkeypatch.setattr(ps, "moe_intermediate_of", lambda experts: 4096)
    assert ps.planned_marlin_call(experts, device="cuda:0") == (False, value is None)
    assert ps.planned_marlin_call(experts, device=None) == (False, False)          # the plan has no card to ask: it books the larger one
