# SPDX-License-Identifier: Apache-2.0
"""formhp-sharedside-fix-1029: FORMHP-SHARED-SIDE ran the shared expert on a side stream and its gate product read ``gs[1]`` -- the FFN
read's sigmoid(gate . h), a fresh tensor of the MAIN stream whose only owner (``moe._hc_gate_sh``) the method drops -- without telling
the caching allocator, so the main stream's next small allocation could take the block before the side stream read it (183k: greedy
output 1 run in 3 different, bs1 accept 2.5 -> 1.5; 183l with SHARED_SIDE off 3/3 bit-identical). CPU only: the pinned contract is
that the consumer stream is recorded on the gate tensor, the product is unchanged, and a CPU tensor is left alone.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeCuda(torch.Tensor):
    """A CPU tensor that claims to live on a card and records ``record_stream`` calls."""

    recorded: list = []

    @property
    def is_cuda(self):  # noqa: D401
        return True

    def record_stream(self, stream):
        _FakeCuda.recorded.append(stream)


def _block(h, gate):
    return types.SimpleNamespace(
        _replicated_uneven_shared_expert=False,
        shared_expert=lambda x: x * 2.0,
        shared_expert_gate=object(),
        _hc_gate_sh=(h, gate),
    )


def test_side_stream_consumer_is_recorded_on_the_gate_and_the_product_is_unchanged(monkeypatch):
    _FakeCuda.recorded.clear()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: ("side-stream", device))
    h = torch.randn(8, 16)
    gate = torch.rand(8, 1).as_subclass(_FakeCuda)
    blk = _block(h, gate)
    out = Qwen2MoeSparseMoeBlock._forward_shared_experts(blk, h)
    assert _FakeCuda.recorded == [("side-stream", gate.device)]
    assert blk._hc_gate_sh is None  # the attribute still gives up its reference (one use per read)
    assert torch.equal(out.as_subclass(torch.Tensor), (gate.as_subclass(torch.Tensor) * (h * 2.0)))


def test_cpu_gate_is_not_recorded(monkeypatch):
    called = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: called.append(device))
    h = torch.randn(4, 16)
    gate = torch.rand(4, 1)
    out = Qwen2MoeSparseMoeBlock._forward_shared_experts(_block(h, gate), h)
    assert called == [] and torch.equal(out, gate * (h * 2.0))
