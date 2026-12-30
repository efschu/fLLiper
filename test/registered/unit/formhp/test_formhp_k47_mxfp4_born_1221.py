# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k47): the MXFP4 group format is BORN in a 3080's exportable allocation.

Production 105d88e0f8 (TP1/TP2): "FORMHP-SWAP p2p=off ... arena adoption: layer 0: not born in an exportable allocation" -- the compressed-
tensors MXFP4 scheme created its fields in torch memory and the grouped format said ``born_in_place=False``; every host <-> 3080 move went through
the host mailbox. Pinned:
  * the MXFP4 group entry is born in place (the integer group formats keep their move path) and the direct swap reads the CT MXFP4 names;
  * a tier module's four big fields are views of the born arena (``born_for_create``), the in-place Marlin repack writes the stock bytes into the SAME
    storage, ``_born_intact`` is '' and the adoption takes the layer without moving anything (formb175's move path cannot run);
  * MUTANT (the create of before, no birth): the adoption refuses by name -- p2p stays off.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_expert_kind_1219 as KK  # noqa: E402
from test_formhp_expert_kind_1219 import ml5_boot  # noqa: E402,F401 -- the boot of the ml5-mxfp4 adapter on the MXFP4 group entry
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as fsd  # noqa: E402
from flliper.srt.layers.quantization import marlin_utils_fp4 as mf  # noqa: E402
from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_mxfp4_moe as CTMX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

NAMES = ("w13_weight_packed", "w2_weight_packed", "w13_weight_scale", "w2_weight_scale")


def _cpu_alloc(size):
    return ("cpu-handle", torch.zeros(int(size), dtype=torch.uint8))


def _create(monkeypatch, born):
    layer = torch.nn.Module()
    layer._formhp_tier_module = True
    layer.moe_runner_config = SimpleNamespace(is_gated=False)
    if born:
        monkeypatch.setattr(fsd, "born_for_create", lambda lay, specs, host_staged=False: fsd.born_tensors(lay, specs, world=5, alloc=_cpu_alloc))
    else:
        monkeypatch.setattr(fsd, "born_for_create", lambda lay, specs, host_staged=False: None)
    sch = SimpleNamespace(group_size=CTMX.MXFP4_GROUP_SIZE, has_input_global_scale=False)
    CTMX.CompressedTensorsW4A16Mxfp4MoE.create_weights(sch, layer, num_experts=KK.N, hidden_size=KK.H, intermediate_size_per_partition=KK.I,
                                                       params_dtype=torch.bfloat16)
    return layer, sch


def _load_and_repack(layer, sch, monkeypatch):
    """The loader's copy of the checkpoint bytes into the parameters, then the scheme's in-place repack (its tier branch, on CPU)."""
    src = KK._Layer(KK._experts(seed=71), 1)
    with torch.no_grad():
        layer.w13_weight_packed.data.copy_(src.w13_weight.data)
        layer.w2_weight_packed.data.copy_(src.w2_weight.data)
        layer.w13_weight_scale.data.copy_(src.w13_weight_scale.data)
        layer.w2_weight_scale.data.copy_(src.w2_weight_scale.data)
    monkeypatch.setattr(mf, "gptq_marlin_repack", lambda b_q_weight, perm, size_k, size_n, num_bits: mgb._ref_repack(b_q_weight, perm, size_k, size_n,
                                                                                                                       num_bits), raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda dev, n: torch.zeros(4, dtype=torch.int32))
    layer.w13_weight = layer.w13_weight_packed
    layer.w2_weight = layer.w2_weight_packed
    try:
        mf.prepare_moe_mxfp4_layer_for_marlin_inplace(layer, num_w13_shards=sch.w13_num_shards, reuse_storage=True)
    finally:
        for n in ("w13_weight", "w2_weight"):
            if n in layer._parameters:
                del layer._parameters[n]
    stock = KK._Layer(KK._experts(seed=71), 1)
    mf.prepare_moe_mxfp4_layer_for_marlin(stock, num_w13_shards=1)
    return stock


def test_the_mxfp4_group_entry_is_born_in_place_and_the_direct_swap_reads_the_ct_names(ml5_boot):
    assert G.GROUPED.ops.entry_for(KK.D).born_in_place is True
    assert fsd._fmt().born_in_place is True
    assert dict(fsd._born_fields()) == {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "s13": "w13_weight_scale", "s2": "w2_weight_scale"}
    from flliper.srt.expfmt.loaders import awq

    zp = getattr(awq, "CT_INT_ZP_DESC", None) or getattr(awq, "AWQ_DESC", None)
    if zp is not None and str(getattr(zp, "number", "")) != "fp4-e2m1":
        assert G.GROUPED.ops.entry_for(zp).born_in_place is False             # the integer group formats keep the move path


def test_a_tier_module_is_born_in_the_arena_and_the_inplace_repack_keeps_it(ml5_boot, monkeypatch):
    layer, sch = _create(monkeypatch, born=True)
    arena = getattr(layer, "_formhp_direct_arena", None)
    assert arena is not None
    base = int(arena.buf.data_ptr())
    for f, n in fsd._born_fields():
        off, per, cnt = arena.layout.fields[f]
        p = getattr(layer, n)
        assert int(p.data_ptr()) == base + int(off) and int(p.numel() * p.element_size()) == int(per) * int(cnt) and int(p.shape[0]) == KK.N, n
    stock = _load_and_repack(layer, sch, monkeypatch)
    assert fsd._born_intact(layer, 0, arena) == ""                            # still the born views after the repack
    for n, s in zip(NAMES, ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")):
        a, b = getattr(stock, s).data, getattr(layer, n).data
        assert torch.equal(KK._bytes(a), KK._bytes(b)), n                     # the stock Marlin bytes
    lay, why = fsd.adopt_born(layer, 0, arena)
    assert why == "" and lay is not None
    got = fsd.adopt_layers({0: layer}, alloc=_cpu_alloc, world=5)
    assert got.why == "" and got.born == 1 and got.moved_bytes == 0           # nothing moved (formb175's path never runs)


def test_mutant_the_create_of_before_leaves_p2p_off(ml5_boot, monkeypatch):
    layer, sch = _create(monkeypatch, born=False)
    assert getattr(layer, "_formhp_direct_arena", None) is None
    _load_and_repack(layer, sch, monkeypatch)
    got = fsd.adopt_layers({0: layer}, alloc=_cpu_alloc, world=5)
    assert "not born in an exportable allocation" in got.why
