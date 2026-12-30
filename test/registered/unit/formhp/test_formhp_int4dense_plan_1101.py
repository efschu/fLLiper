# SPDX-License-Identifier: Apache-2.0
"""formhp-int4dense-1101 (planner phantom): the plan's dense post is the checkpoint's dense set AS SHIPPED, whatever the weight format. CPU only.

formb229d int4 (INT4-Mixed AutoRound, w6a16 Humming + w8a16 Marlin + BF16 norms): ``FORMHP-LOAD-LEDGER dense_gib=4.126 plan_dense_gib=7.451`` -- the plan priced
the SPEC's 6.85 GiB BF16 dense set (``FORMHP-PLAN post dense_gib = 6.850 source=seed``) because the checkpoint census (formhp_dense_quant) only replaces it
for a BF16 FP8 set, and an int4 checkpoint has none (packed int32 + scales are "kept", not FP8-able): 3.3 GiB of host expert slots booked for weights that
never load. ``_measure_posts`` now prices the headers' bytes of every host-dense tensor (not expert / mtp / visual / PLE / embed / lm_head) when the census
replaced nothing. NVFP4 / AWQ (BF16 dense: census path) stay byte-equal -- their ledger lines read dense_gib == plan_dense_gib (9.216) before and after.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from safetensors.torch import save_file

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

GIB = 1024.0**3


def _checkpoint(tmp_path, tensors):
    save_file(tensors, str(tmp_path / "model-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001.safetensors" for n in tensors}}))
    return str(tmp_path)


def _int4_like():
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)  # noqa: E731
    f16 = lambda *s: torch.zeros(*s, dtype=torch.float16)  # noqa: E731
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    return {
        "model.layers.0.linear_attn.in_proj_qkvz.weight_packed": i32(96, 16),   # w6 dense bitstream
        "model.layers.0.linear_attn.in_proj_qkvz.weight_scale": f16(96, 4),
        "model.layers.0.linear_attn.out_proj.weight_packed": i32(64, 16),
        "model.layers.0.linear_attn.out_proj.weight_scale": f16(64, 4),
        "model.layers.0.linear_attn.norm.weight": bf(128),
        "model.layers.0.mlp.shared_experts.up_proj.weight_packed": i32(32, 8),   # shared experts are dense, not routed
        "model.layers.0.mlp.gate.weight": bf(16, 32),                            # the router
        "model.layers.0.mlp.experts.0.up_proj.weight_packed": i32(512, 512),     # routed: never dense
        "model.embed_tokens.weight": bf(64, 32),
        "lm_head.weight": bf(64, 32),
        "mtp.layers.0.mlp.fc.weight": bf(8, 8),
        "model.visual.blocks.0.attn.qkv.weight": bf(8, 8),
    }


def _shipped(t):
    return sum(v.numel() * v.element_size() for n, v in t.items()
               if ".experts." not in n and not n.startswith("mtp.") and "visual." not in n and "embed_tokens" not in n and not n.startswith("lm_head."))


def test_a_non_bf16_dense_set_is_priced_as_shipped_not_as_the_spec_post(tmp_path, monkeypatch):
    tensors = _int4_like()
    d = _checkpoint(tmp_path, tensors)
    seed = fp.FormHPPosts.measured_formb(mtp_gib=2.51)
    assert seed.dense_gib == 6.85  # what formb229d booked
    posts, why = fc._measure_posts(seed, d)
    assert abs(posts.dense_gib * GIB - _shipped(tensors)) < 1.0, (posts.dense_gib * GIB, _shipped(tensors))
    assert posts.dense_gib < 1e-3 < seed.dense_gib
    assert "dense set as shipped" in why and "measured dense set as shipped" in posts.source
    assert abs(posts.embed_head_gib * GIB - 2 * 64 * 32 * 2) < 1.0  # embed + lm_head stay their own post
    assert posts.dense_fp8_savings_gib == seed.dense_fp8_savings_gib  # no FP8 set: nothing freed


def test_the_routed_experts_the_drafter_and_the_tower_are_not_dense(tmp_path):
    t = _int4_like()
    base = _shipped(t)
    t["model.layers.1.mlp.experts.3.down_proj.weight_packed"] = torch.zeros(4096, 4096, dtype=torch.int32)
    t["mtp.layers.0.extra.weight"] = torch.zeros(2048, 2048, dtype=torch.bfloat16)
    t["model.visual.merger.weight"] = torch.zeros(1024, 1024, dtype=torch.bfloat16)
    posts, _ = fc._measure_posts(fp.FormHPPosts.measured_formb(mtp_gib=2.51), _checkpoint(tmp_path, t))
    assert abs(posts.dense_gib * GIB - base) < 1.0


def test_a_bf16_fp8_set_keeps_the_census_path_byte_for_byte(tmp_path, monkeypatch):
    from flliper.srt import formhp_dense_quant as dq

    t = _int4_like()
    d = _checkpoint(tmp_path, t)
    census = dq.DenseFp8Census(dense_bf16_bytes=3 * 2**20, dense_fp8_bytes=2**20, dense_kept_bytes=5 * 2**20)
    monkeypatch.setattr(dq, "dense_fp8_census_from_dir", lambda model_dir: census)
    posts, why = fc._measure_posts(fp.FormHPPosts.measured_formb(mtp_gib=2.51), d)
    assert posts.dense_gib == (3 * 2**20 + 5 * 2**20) / GIB  # the census' two halves, as before
    assert "measured dense set as shipped" not in posts.source
    assert posts.dense_fp8_savings_gib == census.dense_savings_bytes / GIB


def test_an_unreadable_checkpoint_keeps_the_spec_posts(tmp_path):
    seed = fp.FormHPPosts.measured_formb(mtp_gib=2.51)
    posts, why = fc._measure_posts(seed, str(tmp_path))
    assert posts.dense_gib == seed.dense_gib and "spec posts" in why


def test_the_ledger_detail_names_dtypes_and_the_largest_parameters():
    rows = [("a.weight", torch.bfloat16, 3 * 2**30), ("b.weight_packed", torch.int32, 2**30), ("c.norm", torch.float32, 2**20),
            ("d.weight", torch.bfloat16, 2 * 2**30)]
    line = fc.dense_ledger_detail(rows, top=2)
    assert line.startswith("by_dtype torch.bfloat16=5.000,torch.int32=1.000,torch.float32=0.001")
    assert "largest a.weight[torch.bfloat16]=3.000, d.weight[torch.bfloat16]=2.000" in line and "c.norm" not in line
