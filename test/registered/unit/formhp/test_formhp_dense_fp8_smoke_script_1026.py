# SPDX-License-Identifier: Apache-2.0
"""CPU half of scripts/formhp/formhp_dense_fp8_smoke.py: argument parsing, checkpoint resolution, module selection
(every selected module is one the armed seam really gives the FP8 method), --list and the refusals. The GPU half
(numerics + latency on the 5090) runs in the image; see the formhp-fp8-1026 report."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_dense_quant as fdq

ROOT = Path(__file__).resolve().parents[4]
NVIDIA = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
DEALIGNAI = "/tmp/formb_dry/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"


def _smoke():
    spec = importlib.util.spec_from_file_location("formhp_dense_fp8_smoke", ROOT / "scripts/formhp/formhp_dense_fp8_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


def _run(mod, argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = mod.main(argv)
    line = [l for l in buf.getvalue().splitlines() if l.startswith(mod.MARKER)]
    assert len(line) == 1, buf.getvalue()
    return code, json.loads(line[0][len(mod.MARKER):])


def test_args():
    mod = _smoke()
    a = mod.build_parser().parse_args([])
    assert a.tokens == [1, 4, 16, 64, 256, 4096] and a.rot_mib == 400.0 and a.graph_max_t == 256 and not a.tune and a.iters == 50 and a.warmup == 10 and not a.list
    assert mod.build_parser().parse_args(["--tokens", "1,4"]).tokens == [1, 4]
    for bad in ("0", "x", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            mod.parse_tokens(bad)


def _synthetic_map():
    L = "model.language_model.layers."
    names = [f"{L}3.self_attn.{x}_proj.weight" for x in "qkvo"] + [f"{L}3.self_attn.indexer.index_qk_proj.weight"]
    for g in (0, 1):
        names += [f"{L}{g}.linear_attn.in_proj_{x}.weight" for x in ("qkv", "z")] + [f"{L}{g}.linear_attn.out_proj.weight"]
        names += [f"{L}{g}.mlp.shared_expert.{x}_proj.weight" for x in ("gate", "up", "down")]
        names += [f"{L}{g}.attn_hyper_connection.input_mix_weight_{x}.weight" for x in ("down", "up")]
    names += ["lm_head.weight", "model.language_model.embed_tokens.weight"]
    return {n: "x.safetensors" for n in names}


def test_selection_picks_the_first_attention_and_gdn_layer_and_every_kind():
    mod = _smoke()
    specs = mod.select_modules(_synthetic_map())
    assert [s.name for s in specs] == ["attn_qkv", "attn_o", "attn_index_qk", "gdn_in_proj_qkvz", "gdn_out_proj",
                                       "shared_gate_up", "shared_down", "hc_mix_down", "hc_mix_up", "lm_head"]
    by = {s.name: s for s in specs}
    assert by["attn_qkv"].prefix == "model.language_model.layers.3.qkv_proj" and len(by["attn_qkv"].tensors) == 3
    assert by["gdn_in_proj_qkvz"].prefix.startswith("model.language_model.layers.0.")
    with pytest.raises(KeyError):
        m = _synthetic_map()
        del m["lm_head.weight"]
        mod.select_modules(m)


@pytest.mark.parametrize("ckpt", [NVIDIA, DEALIGNAI])
def test_list_on_the_real_checkpoint_and_every_module_takes_the_fp8_method(ckpt):
    if not os.path.exists(os.path.join(ckpt, "model.safetensors.index.json")):
        pytest.skip(f"{ckpt} not on this box")
    mod = _smoke()
    code, out = _run(mod, ["--model-dir", ckpt, "--list"])
    assert code == 0 and out["list"] and out["model_dir"] == ckpt and len(out["modules"]) == 10
    from flliper.srt.formhp_loader_plan import _safetensors_header

    wm = mod.load_weight_map(ckpt)
    headers = {}
    for m in out["modules"]:
        shapes = []
        for t in m["tensors"]:
            shard = wm[t]
            headers.setdefault(shard, _safetensors_header(os.path.join(ckpt, shard)))
            meta = headers[shard][t]
            assert meta["dtype"] == "BF16", (t, meta["dtype"])
            shapes.append(meta["shape"])
        rows, cols = sum(s[0] for s in shapes), shapes[0][1]
        assert all(s[1] == cols for s in shapes)
        want = "fp8_head" if m["cls"] == "lm_head" else "fp8"
        assert fdq.module_quant_action(m["prefix"], (rows, cols), torch.bfloat16).action == want, m


def test_refusals_without_checkpoint_or_cuda(tmp_path, monkeypatch):
    mod = _smoke()
    code, out = _run(mod, ["--model-dir", str(tmp_path / "nope")])
    assert code == 2 and not out["ok"] and "no checkpoint" in out["refused"]
    d = tmp_path / "ck"
    d.mkdir()
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": _synthetic_map()}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code, out = _run(mod, ["--model-dir", str(d)])
    assert code == 2 and out["refused"] == "no CUDA device"


def test_gemv_sweep_grid_is_pruned_and_valid():
    mod = _smoke()
    for n, k in ((248320, 2560), (2560, 6144), (16384, 2560), (320, 10240), (10240, 320)):
        grid = mod.gemv_sweep_configs(n, k, 170)
        assert grid and len(grid) <= 120, (n, k, len(grid))
        for bn, bk, split, warps, stages in grid:
            assert bn in (16, 32, 64, 128) and bk in (128, 256, 512) and warps in (4, 8) and stages == 3
            assert split == 1 or (k // split >= 2 * bk and -(-n // bn) * split // 2 < 4 * 170)
    # lm_head has CTAs to spare: no split at all
    assert {c[2] for c in mod.gemv_sweep_configs(248320, 2560, 170)} == {1}
    # attn o (160 CTAs at BN 16): splits are measured
    assert {4, 8} <= {c[2] for c in mod.gemv_sweep_configs(2560, 6144, 170)}


def test_crossover_small_t():
    mod = _smoke()

    def m(gemv_us, w8a8_us):
        return {"gemv": {"us": gemv_us}, "w8a8": {"us": w8a8_us}}

    meas = {"a": {"1": m(10, 30), "4": m(12, 30), "16": m(40, 30)}, "b": {"1": m(5, 6), "4": m(6, 6), "16": m(20, 10)}}
    assert mod.crossover_small_t(meas) == 4
    meas["a"]["1"] = m(40, 30)
    assert mod.crossover_small_t(meas) == 0  # W8A8 already wins at T=1
    assert mod.crossover_small_t({}) == 0
