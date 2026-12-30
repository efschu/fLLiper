# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k43): the MTP head's Marlin repack from the CPU leaves no dead block in the weights tag pool
(K3⁵ 21.12.:
the MTP load added 11 segments and +0.15 GiB inactive to tag=weights).

Pinned (CPU, the pdflip scopes and the repack replaced by recorders):
  * every chunk's working set -- the ``.to(dev)`` copies and the repack -- runs inside ``transient_load_scope`` (MUTANT: without it the repack
    runs in the tag pool);
  * the block's Marlin tensors and its workspace are born under ``back_into_tag_pool(force=True)`` (a plain ``back_into_tag_pool`` is a no-op
    inside a transient scope -- the survivors would die with the transient pool);
  * the result is the chunks' repack in expert order, the checkpoint-layout parameters are released.
"""

from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _moe(num_experts=70):
    g = torch.Generator().manual_seed(1221)
    mk = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return NS(num_experts=num_experts, gate=torch.zeros(1, dtype=torch.bfloat16),
              experts_w1_packed=torch.nn.Parameter(mk(num_experts, 6, 4), requires_grad=False),
              experts_w2_packed=torch.nn.Parameter(mk(num_experts, 4, 3), requires_grad=False),
              experts_w1_scale=torch.nn.Parameter(mk(num_experts, 6, 2), requires_grad=False),
              experts_w2_scale=torch.nn.Parameter(mk(num_experts, 4, 1), requires_grad=False))


@pytest.fixture
def rec(monkeypatch):
    """The scope recorder: state 'tag' (the weights tag pool), 'transient' inside transient_load_scope, 'tag' again under
    back_into_tag_pool(force=True) inside it; a plain back_into_tag_pool inside the transient scope stays 'transient' (the saver's rule)."""
    from flliper.srt.layers.quantization import marlin_utils, marlin_utils_fp4
    from flliper.srt.managers import pdflip_memory_saver as pms

    r = NS(state=["tag"], repack=[], empty=[], ws=[], scopes=[])

    @contextlib.contextmanager
    def transient_load_scope(reason):
        r.scopes.append(reason)
        r.state.append("transient")
        try:
            yield True
        finally:
            r.state.pop()

    @contextlib.contextmanager
    def back_into_tag_pool(force=False):
        inside = r.state[-1] == "transient"
        r.state.append("tag" if (force or not inside) else "transient")
        try:
            yield inside
        finally:
            r.state.pop()

    def fake_repack(shell, num_w13_shards=1):
        r.repack.append(r.state[-1])
        for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            setattr(shell, n, torch.nn.Parameter(getattr(shell, n).data * 2, requires_grad=False))

    def fake_ws(dev, n):
        r.ws.append(r.state[-1])
        return torch.zeros(n, dtype=torch.int32)

    real_empty = torch.empty

    def empty(*a, **kw):
        if "device" in kw:
            r.empty.append(r.state[-1])
        return real_empty(*a, **kw)

    monkeypatch.setattr(pms, "transient_load_scope", transient_load_scope)
    monkeypatch.setattr(pms, "back_into_tag_pool", back_into_tag_pool)
    monkeypatch.setattr(marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin", fake_repack)
    monkeypatch.setattr(marlin_utils, "marlin_make_workspace", fake_ws)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch, "empty", empty)
    return r


def test_the_chunks_run_transient_and_only_the_survivors_are_born_in_the_tag_pool(rec):
    from flliper.srt.models.mistral_large_5 import LatentShortcutMoE

    moe = _moe(70)
    src = {k: getattr(moe, k).data.clone() for k in ("experts_w1_packed", "experts_w2_packed", "experts_w1_scale", "experts_w2_scale")}
    LatentShortcutMoE.prepare_marlin_from_cpu(moe, torch.device("cpu"), chunk=32)
    assert rec.scopes == ["ml5-mtp-marlin"]
    assert rec.repack == ["transient"] * 3                                  # 70 experts in chunks of 32: 32 + 32 + 6
    assert rec.empty.count("tag") == 4 and "transient" not in rec.empty    # w1 / w2 / s1 / s2 survivors, born back in the tag pool
    assert rec.ws == ["tag"]
    for key, name in (("w1", "experts_w1_packed"), ("w2", "experts_w2_packed"), ("s1", "experts_w1_scale"), ("s2", "experts_w2_scale")):
        assert torch.equal(moe.marlin[key], src[name] * 2)                  # the chunks' repack, in expert order
        assert getattr(moe, name).numel() == 0                              # the checkpoint layout released
    assert rec.state == ["tag"]


def test_without_a_memory_saver_the_repack_runs_as_before(monkeypatch):
    """No pdflip memory saver in the build (the import fails): the ordinary allocator, the same result."""
    from flliper.srt.layers.quantization import marlin_utils, marlin_utils_fp4
    from flliper.srt.models.mistral_large_5 import LatentShortcutMoE

    monkeypatch.setattr(marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin",
                        lambda shell, num_w13_shards=1: [setattr(shell, n, torch.nn.Parameter(getattr(shell, n).data + 1, requires_grad=False))
                                                         for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")])
    monkeypatch.setattr(marlin_utils, "marlin_make_workspace", lambda dev, n: torch.zeros(n, dtype=torch.int32))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "flliper.srt.managers.pdflip_memory_saver", None)
    moe = _moe(40)
    w1 = moe.experts_w1_packed.data.clone()
    LatentShortcutMoE.prepare_marlin_from_cpu(moe, torch.device("cpu"), chunk=32)
    assert torch.equal(moe.marlin["w1"], w1 + 1) and moe.marlin["ws"].numel() == 4
