# SPDX-License-Identifier: Apache-2.0
"""Read a projection's directions off TWO checkpoints: a base model and a copy of it whose ``o_proj`` was edited by a directional ablation.

    python -m flliper.srt.projection.from_checkpoints --base DIR --variant DIR --out DIR --name abl

An ablated layer is ``W' = W - g d (d^T W)``: the difference has rank one, its column is the direction, and ``g`` follows from ``d^T W`` and
``d^T (W' - W)``. No calibration and no data set. Every layer is checked: what is left of the difference behind ``-g d (d^T W)`` must be the
rounding of the stored dtype (``--residual-max``), otherwise the edit was of another kind and the tool refuses instead of writing an
approximation. Host only, one tensor pair at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Tuple

LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.o_proj\.weight$")


def _index(path: str) -> Dict[str, str]:
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open

    with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def _tensor(path: str, index: Dict[str, str], name: str) -> Any:
    from safetensors import safe_open

    with safe_open(os.path.join(path, index[name]), "pt") as f:
        return f.get_tensor(name)


def read_layer(w: Any, v: Any, rounds: int = 30) -> Tuple[Any, float, float, float]:
    """(unit direction, g, |d^T W|, residual share of the difference) of one edited layer."""
    import torch

    w, v = w.to(torch.float64), v.to(torch.float64)
    dw = v - w
    if not bool(dw.any()):
        raise ValueError("the two layers are equal")
    d = dw[:, int(dw.pow(2).sum(0).argmax())].clone()       # a column of a rank-1 difference is its direction already
    for _ in range(rounds):                                 # power iteration: what rounding mixed into one column averages out
        d = dw @ (dw.T @ d)
        d /= d.norm()
    a, b = d @ w, d @ dw
    g = -float((a @ b) / (a @ a))
    rest = float((dw + g * torch.outer(d, a)).norm() / dw.norm())
    if float(d[int(d.abs().argmax())]) < 0:                 # the sign carries nothing (d d^T): one spelling, one hash
        d = -d
    return d.to(torch.float32), g, float(a.norm()), rest


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="abl")
    p.add_argument("--max-scale", type=float, default=1.5)
    p.add_argument("--residual-max", type=float, default=0.03)
    a = p.parse_args(argv)
    from safetensors.torch import save_file

    from flliper.srt.projection.artifact import FORMAT_VERSION, TAP, read_directions, read_manifest, sha256_file

    base, var = _index(a.base), _index(a.variant)
    with open(os.path.join(a.base, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    text = cfg.get("text_config", cfg)
    tensors, layers = {}, []
    for name in sorted((n for n in base if LAYER.search(n)), key=lambda n: int(LAYER.search(n).group(1))):
        n = int(LAYER.search(name).group(1))
        if name.startswith("mtp.") or ".mtp." in name:
            print(f"{name}: the model's own draft layer, left out (a draft decides no token)")
            continue
        w, v = _tensor(a.base, base, name), _tensor(a.variant, var, name)
        if w.shape != v.shape or not w.is_floating_point() or not v.is_floating_point():
            raise SystemExit(f"{name}: {tuple(w.shape)} {w.dtype} against {tuple(v.shape)} {v.dtype}")
        if bool((w == v).all()):
            continue
        d, g, norm, rest = read_layer(w, v)
        print(f"{name}: strength {g:.4f}  |d.W| {norm:.5g}  rest {rest * 100:.2f} %")
        if rest > a.residual_max:
            raise SystemExit(f"{name}: {rest * 100:.1f} % of the difference is no rank-1 ablation: nothing written")
        t = f"layer_{n:06d}"
        tensors[t] = d.contiguous()
        layers.append({"layer": n, "tensor": t, "directions": 1, "reference_strength": round(g, 6), "base_row_norm": norm, "validated_formats": []})
    if not layers:
        raise SystemExit("no o_proj differs: nothing to read")
    os.makedirs(a.out, exist_ok=True)
    tf = os.path.join(a.out, "directions.safetensors")
    save_file(tensors, tf)

    def digest(path: str) -> str:
        h = hashlib.sha256()
        for fn in ("config.json", "model.safetensors.index.json"):
            q = os.path.join(path, fn)
            if os.path.exists(q):
                with open(q, "rb") as f:
                    h.update(f.read())
        return "sha256:" + h.hexdigest()

    doc = {
        "format_version": FORMAT_VERSION,
        "projection": {"name": a.name, "tap_point": TAP, "compute_dtype": "float32", "default_strength": 0.0, "max_scale": a.max_scale, "steps": [0.25, 0.5]},
        "model": {"architecture": (cfg.get("architectures") or ["?"])[0], "hidden_size": int(text["hidden_size"]), "layer_count": int(text["num_hidden_layers"]),
                  "base_model_digest": digest(a.base)},
        "calibration": {"method": "checkpoint-delta-rank-1-v1", "variant_model_digest": digest(a.variant)},
        "layers": layers,
        "artifacts": {"tensor_file": "directions.safetensors", "tensor_sha256": sha256_file(tf)},
    }
    mf = os.path.join(a.out, "manifest.json")
    with open(mf, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    m = read_manifest(mf)
    read_directions(m)
    print(f"{mf}: {len(layers)} layers, hash {m.content_hash[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
