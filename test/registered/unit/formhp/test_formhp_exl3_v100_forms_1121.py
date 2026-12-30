# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (6): EXL3 in the V100's own format selection (flliper.srt.layers.moe.formhp_v100_forms).


Pinned here (CPU only):
  * a checkpoint whose quantization_config says exl3 is the format ``exl3`` (never "unknown" -> a refused seat);
  * the selection is the RAW form (the checkpoint's own rows in the arena, the same bytes as on every other card), fp16 activations,
    every expert of a layer allowed; widths that are not Hadamard blocks are refused by name;
  * one expert of the real geometry at K = 4 is 2 476 800 B on the card (trellis + suh + svh; the unit the HBM floor reads);
  * with the real checkpoint's headers (a header-only copy, when present) the bytes come from the per-layer bit rates.
"""

from __future__ import annotations

import os

import pytest

from flliper.srt.layers.moe import formhp_v100_forms as F

SPARSE = os.environ.get("FLLIPER_EXL3_SPARSE_CKPT", "/models/sparse/Qwen3.8-Flash-Next-exl3-4.05bpw")
CFG = {"quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 4.05, "head_bits": 6, "codebook": "mul1", "mtp_bits": 4}}


def _g(hidden=2560, inter=640, experts=512, top_k=10, layers=48):
    return F.Geometry(hidden, inter, experts, top_k, layers, "test")


def test_an_exl3_checkpoint_is_the_format_exl3():
    fmt, ev = F.format_from_config(CFG)
    assert fmt == "exl3" and "4.05" in ev and "mul1" in ev
    assert F.format_from_config({"text_config": CFG})[0] == "exl3"
    assert F.format_from_config({"quantization_config": {"quant_method": "exl3"}})[1].endswith("3inst")
    assert "exl3" in F.PROVIDERS and F.PROVIDERS["exl3"].built and F.matrix()["exl3"].startswith("BUILT")
    assert F.DEFAULT_ACT["exl3"] == "fp16"


def test_the_selection_is_the_raw_form_with_fp16_activations():
    sel = F.select("exl3", _g(), env={})
    assert (sel.format, sel.form, sel.act, sel.max_experts_per_layer, sel.shards) == ("exl3", "raw", "fp16", 512, 1)
    assert sel.kernel_label() == "exl3-trellis-m8n8k4" and "format=exl3 form=raw" in sel.on_line()
    assert sel.handshake() == {"format": "exl3", "form": "raw", "act": "fp16", "n_experts": 512, "max_experts_per_layer": 512}
    assert F.select("exl3", _g(512, 384, 8, 4, 2), env={}).form == "raw"                  # five-block and three-block widths alike
    with pytest.raises(F.V100FormRefused, match="multiples of 128"):
        F.select("exl3", _g(2560, 600), env={})
    with pytest.raises(F.V100FormRefused, match="q8_1"):
        F.select("exl3", _g(), env={F.ACT_ENV: "exl3=q8_1"})


def test_one_expert_of_the_real_geometry_is_2476800_bytes_on_the_card():
    sel = F.select("exl3", _g(), env={})
    assert F.expert_bytes(sel) == 3 * (2560 * 640 * 4 // 8 + 2 * 2560 + 2 * 640) == 2476800
    assert F.physics_floor_ms(sel, "", held_per_layer=96, rows=8, layers=48, bw_gbs=900.0) > 0.0


@pytest.mark.skipif(not os.path.exists(os.path.join(SPARSE, "config.json")), reason="no header-only copy of the checkpoint")
def test_the_real_checkpoints_headers_select_and_price_the_experts():
    sel = F.select_for_checkpoint(SPARSE, env={})
    g = sel.geometry
    assert (sel.format, sel.form) == ("exl3", "raw") and (g.hidden, g.inter, g.n_experts, g.top_k, g.n_layers) == (2560, 640, 512, 10, 48)
    assert F.expert_bytes(sel, SPARSE) == 2476800 and F.expert_bytes(sel, SPARSE, layer=47) == 2476800
