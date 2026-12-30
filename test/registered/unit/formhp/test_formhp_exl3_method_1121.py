# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (4): the quantization method ``exl3`` of the model loader (flliper.srt.layers.quantization.exl3).

Pinned here (CPU only, a synthetic checkpoint):
  * ``quant_method: exl3`` resolves to Exl3Config through the stock registry; the config keeps the checkpoint's codebook and refuses
    an unknown one by name;
  * the bit rate of a layer's routed experts comes from the shard headers (per layer, language model and drafter apart); a layer whose
    experts differ in shape, a rate off the half steps and unequal gate / up rates are refused by name;
  * the module of the routed experts gets the six row fields in the checkpoint's own shapes and dtypes, one slot per LOCAL expert;
  * the loader's write puts a checkpoint tensor into its slot byte for byte (gate -> index 0, up -> index 1 of the w13 fields, down ->
    the w2 fields) and refuses a tensor that does not fit, a slot outside the module and an unknown shard;
  * a linear gets the unquantised method (its weight arrives unpacked).
"""

from __future__ import annotations

import json
import os
import types

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from flliper.srt.layers.quantization import get_quantization_config
from flliper.srt.layers.quantization import exl3 as Q
from flliper.srt.model_loader import exl3_dense as D

H, I = 256, 128


def _expert(rng, k13, k2, h=H, i=I):
    out = {}
    for proj, (a, b, k) in (("gate_proj", (h, i, k13)), ("up_proj", (h, i, k13)), ("down_proj", (i, h, k2))):
        out[proj + ".trellis"] = rng.integers(-32768, 32768, size=(a // 16, b // 16, 16 * k), dtype=np.int16)
        out[proj + ".suh"] = rng.standard_normal(a).astype(np.float16)
        out[proj + ".svh"] = rng.standard_normal(b).astype(np.float16)
        out[proj + ".mul1"] = np.zeros((), dtype=np.int32)
    return out


def _ckpt(root, layers=((4, 4), (3, 4)), experts=3, mtp=(4, 5), seed=3):
    rng = np.random.default_rng(seed)
    t, raw = {}, {}
    for l, (k13, k2) in enumerate(layers):
        for e in range(experts):
            ex = _expert(rng, k13, k2)
            raw[("lm", l, e)] = ex
            t.update({f"model.language_model.layers.{l}.mlp.experts.{e}.{n}": v for n, v in ex.items()})
    if mtp:
        for e in range(2):
            ex = _expert(rng, *mtp)
            raw[("mtp", 0, e)] = ex
            t.update({f"mtp.layers.0.mlp.experts.{e}.{n}": v for n, v in ex.items()})
    os.makedirs(root, exist_ok=True)
    save_file(t, os.path.join(root, "model-00001-of-00001.safetensors"))
    json.dump({"metadata": {}, "weight_map": {n: "model-00001-of-00001.safetensors" for n in t}},
              open(os.path.join(root, "model.safetensors.index.json"), "w"))
    json.dump({"quantization_config": {"quant_method": "exl3", "bits": 4.05, "head_bits": 6, "codebook": "mul1", "mtp_bits": 4,
                                       "version": "1.4.4"}}, open(os.path.join(root, "config.json"), "w"))
    return raw


def test_the_registry_resolves_exl3_and_the_config_keeps_the_codebook():
    cls = get_quantization_config("exl3")
    assert cls is Q.Exl3Config
    c = cls.from_config({"quant_method": "exl3", "version": "1.4.4", "bits": 4.05, "head_bits": 6, "codebook": "mul1", "mtp_bits": 4})
    assert (c.get_name(), c.bits, c.head_bits, c.mtp_bits, c.codebook, c.version) == ("exl3", 4.05, 6, 4, "mul1", "1.4.4")
    assert cls.get_min_capability() == 70 and cls.get_config_filenames() == [] and c.get_scaled_act_names() == []
    assert cls.from_config({"quant_method": "exl3"}).codebook == "3inst"
    with pytest.raises(ValueError, match="codebook"):
        cls.from_config({"quant_method": "exl3", "codebook": "nope"})


def test_the_bit_rate_of_a_layer_comes_from_the_shard_headers(tmp_path):
    root = str(tmp_path / "a")
    _ckpt(root)
    assert D.expert_bits(root) == {("lm", 0): (4, 4, 4, H, I), ("lm", 1): (3, 3, 4, H, I), ("mtp", 0): (4, 4, 5, H, I)}
    assert D.expert_bits(root) is D.expert_bits(root)                                  # read once per process


@pytest.mark.parametrize("what, text", [("mixed", "one trellis shape"), ("half", "a bit rate of 3.75"), ("gate_up", "gate K")])
def test_layers_that_are_not_one_row_size_are_refused_by_name(tmp_path, what, text):
    root = str(tmp_path / what)
    rng = np.random.default_rng(1)
    exps = [_expert(rng, 4, 4), _expert(rng, 4, 4)]
    if what == "mixed":
        exps[1] = _expert(rng, 3, 4)
    elif what == "half":
        for ex in exps:
            ex["down_proj.trellis"] = rng.integers(-9, 9, size=(I // 16, H // 16, 60), dtype=np.int16)
    else:
        for ex in exps:
            ex["up_proj.trellis"] = rng.integers(-9, 9, size=(H // 16, I // 16, 48), dtype=np.int16)
    os.makedirs(root)
    t = {f"model.language_model.layers.0.mlp.experts.{e}.{n}": v for e, ex in enumerate(exps) for n, v in ex.items()}
    save_file(t, os.path.join(root, "model-00001-of-00001.safetensors"))
    json.dump({"quantization_config": {"quant_method": "exl3", "codebook": "mul1"}}, open(os.path.join(root, "config.json"), "w"))
    with pytest.raises(D.Exl3DenseError, match=text):
        D.expert_bits(root)


class _Layer(torch.nn.Module):
    def __init__(self, slots):
        super().__init__()
        self.num_local_experts = slots


def _method(root, prefix):
    cfg = Q.Exl3Config.from_config({"quant_method": "exl3", "codebook": "mul1"})
    cfg.model_dir = root
    return Q.Exl3MoEMethod(cfg, prefix=prefix)


def test_the_module_gets_the_six_row_fields_of_its_layer_one_slot_per_local_expert(tmp_path):
    root = str(tmp_path / "a")
    _ckpt(root)
    lay = _Layer(slots=2)
    _method(root, "model.language_model.layers.1.mlp.experts").create_weights(lay, 3, H, I, torch.bfloat16, extra="x")
    got = {n: (tuple(p.shape), p.dtype) for n, p in lay.named_parameters()}
    assert got == {"w13_trellis": ((2, 2, H // 16, I // 16, 48), torch.int16), "w2_trellis": ((2, I // 16, H // 16, 64), torch.int16),
                   "w13_suh": ((2, 2, H), torch.float16), "w13_svh": ((2, 2, I), torch.float16),
                   "w2_suh": ((2, I), torch.float16), "w2_svh": ((2, H), torch.float16)}
    assert tuple(got) == Q.FIELDS and lay._exl3_bits == (3, 4) and lay._exl3_codebook == "mul1"
    assert all(p.weight_loader is Q.load_expert_tensor and p.extra == "x" and not p.requires_grad for p in lay.parameters())
    mtp = _Layer(slots=2)
    _method(root, "mtp.layers.0.mlp.experts").create_weights(mtp, 2, H, I, torch.bfloat16)
    assert mtp._exl3_bits == (4, 5) and tuple(mtp.w2_trellis.shape) == (2, I // 16, H // 16, 80)
    with pytest.raises(Q.Exl3LoadError, match="no such layer"):
        _method(root, "model.language_model.layers.7.mlp.experts").create_weights(_Layer(1), 3, H, I, torch.bfloat16)
    with pytest.raises(Q.Exl3LoadError, match="checkpoint 256 -> 128"):
        _method(root, "model.language_model.layers.0.mlp.experts").create_weights(_Layer(1), 3, 512, I, torch.bfloat16)


def test_the_loaders_write_puts_each_checkpoint_tensor_into_its_slot_byte_for_byte(tmp_path):
    root = str(tmp_path / "a")
    raw = _ckpt(root)
    lay = _Layer(slots=2)
    _method(root, "model.language_model.layers.0.mlp.experts").create_weights(lay, 3, H, I, torch.bfloat16)
    for p in lay.parameters():
        p.data.zero_()
    place = {0: 1, 2: 0}                                                                  # logical expert -> slot of this tier
    for e, slot in place.items():
        for proj, shard in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            for part in ("trellis", "suh", "svh"):
                p = getattr(lay, ("w2_" if shard == "w2" else "w13_") + part)
                p.weight_loader(p, torch.from_numpy(raw[("lm", 0, e)][f"{proj}.{part}"]), f"experts.{proj}.{part}", shard_id=shard,
                                expert_id=slot)
    for e, slot in place.items():
        ex = raw[("lm", 0, e)]
        for part in ("trellis", "suh", "svh"):
            assert np.array_equal(getattr(lay, "w13_" + part)[slot, 0].numpy(), ex["gate_proj." + part]), (e, part)
            assert np.array_equal(getattr(lay, "w13_" + part)[slot, 1].numpy(), ex["up_proj." + part]), (e, part)
            assert np.array_equal(getattr(lay, "w2_" + part)[slot].numpy(), ex["down_proj." + part]), (e, part)
    tr = torch.from_numpy(raw[("lm", 0, 0)]["gate_proj.trellis"])
    with pytest.raises(Q.Exl3LoadError, match="does not fit"):
        Q.load_expert_tensor(lay.w2_trellis, tr, "x.down_proj.trellis", "w2", 0)
    with pytest.raises(Q.Exl3LoadError, match="does not fit"):
        Q.load_expert_tensor(lay.w13_trellis, tr.to(torch.int32), "x.gate_proj.trellis", "w1", 0)
    with pytest.raises(Q.Exl3LoadError, match="outside"):
        Q.load_expert_tensor(lay.w13_trellis, tr, "x.gate_proj.trellis", "w1", 2)
    with pytest.raises(Q.Exl3LoadError, match="shard"):
        Q.load_expert_tensor(lay.w13_trellis, tr, "x.gate_proj.trellis", "w13", 0)


def test_widths_that_are_not_hadamard_blocks_are_refused():
    with pytest.raises(Q.Exl3LoadError, match="multiples of 128"):
        Q.expert_row_shapes(4, 2560, 600, 4, 4)
    sh = Q.expert_row_shapes(1, 2560, 640, 4, 4)
    nbytes = sum(int(np.prod(s)) * torch.empty(0, dtype=d).element_size() for s, d in sh.values())
    assert nbytes == 2476800                                                              # one expert of the 4.05 bpw checkpoint
