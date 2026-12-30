# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: load adapter of the ModelOpt NVFP4 export (hf_quant_config.json quant_algo NVFP4 / config.json
quant_method modelopt): per projection ``weight`` uint8 [N, K/2], ``weight_scale`` e4m3 [N, K/16], ``weight_scale_2`` fp32 ->
Projection(codes, scales, factor). Values unchanged. Fremdprojekte: NVIDIA ModelOpt export layout (names only)."""

from __future__ import annotations

from flliper.srt.expfmt.record import Projection
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter


def from_tensors(r, name=""):
    return Projection(r["weight"], r["weight_scale"], float(r["weight_scale_2"]))


def _detect_modelopt(model_dir, cfg, hq):
    """ModelOpt NVFP4: hf_quant_config.json quant_algo NVFP4, or config.json quantization_config modelopt / NVFP4."""
    if isinstance(hq, dict):
        algo = str((hq.get("quantization") or {}).get("quant_algo") or hq.get("quant_algo") or "")
        if algo.upper() == "NVFP4":
            return _desc(), "hf_quant_config.json quant_algo NVFP4"
    q = cfg.get("quantization_config") if isinstance(cfg, dict) else None
    if not isinstance(q, dict) and isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict):
        q = cfg["text_config"].get("quantization_config")
    if isinstance(q, dict):
        method = str(q.get("quant_method") or "")
        if method in ("modelopt", "modelopt_fp4") or str(q.get("quant_algo") or "").upper() == "NVFP4":
            return _desc(), f"config.json quantization_config quant_method {method!r} / quant_algo {q.get('quant_algo')!r}"
    return None


def _desc():
    from flliper.srt.expfmt.formats.nvfp4 import DESCRIPTOR

    return DESCRIPTOR


register_adapter(LoadAdapter("modelopt-nvfp4", "nvfp4", _detect_modelopt, ("weight", "weight_scale", "weight_scale_2"),
                             from_tensors))
