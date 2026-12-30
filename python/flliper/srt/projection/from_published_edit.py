# SPDX-License-Identifier: Apache-2.0
"""The directions of a published rank-1 edit of a Mistral Large 5 model, as an artifact of this package.

    python -m flliper.srt.projection.from_published_edit --edit DIR --params MODEL/params.json --out DIR --name abl

``DIR`` holds what the edit's author publishes beside the edited checkpoint (Lucid: ``W' = W - s Q Q^T W``):

* ``abliteration-edit.npz`` -- ``Q`` [hidden, 1], and per edited place its ``blocks`` index, its kind (``mix`` / ``ffn``) and its strength ``scales``;
* ``bake-stats.txt`` -- per edited WEIGHT ``layers.<n>.<weight> s=<strength> before=<|Q^T W|> after=<as stored> ideal=<|1 - s| x before>``.

The two files are held against each other and against the model's own layer pattern: every weight of the second must be a weight of a place of the
first, with its strength, and the reverse. ``before`` becomes the figure the loader checks the loaded weights by.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List

WEIGHTS = {"attention.wo.weight": ("mixer", "wo"), "ffn.ffn.w2.weight": ("ffn", "w2"), "shared_experts.w2.weight": ("ffn", "shared_w2"),
           "routed_expert_up_proj.weight": ("ffn", "up_proj")}
LINE = re.compile(r"^layers\.(\d+)\.(\S+) s=([-\d.]+) before=([\d.]+) after=([\d.]+) ideal=([\d.]+)")


def _find(d: Any, key: str) -> Any:
    if isinstance(d, dict):
        for k, v in d.items():
            r = v if k == key else _find(v, key)
            if r is not None:
                return r
    return None


def read_edit(edit: str, pattern: str) -> tuple:
    """(Q [hidden], {(block, site): strength}, {(block, site): {weight: |Q^T W| before}}) -- or ValueError where the two files disagree."""
    import numpy as np

    from flliper.srt.configs.mistral_large_5 import FFN_DENSE, FFN_NONE, parse_hybrid_layer_pattern

    z = np.load(os.path.join(edit, "abliteration-edit.npz"), allow_pickle=False)
    q = np.asarray(z["Q"], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 1:
        raise ValueError(f"Q {q.shape}: one direction is what this format carries")
    site = {"mix": "mixer", "ffn": "ffn"}
    strength = {(int(b), site[str(k)]): float(s) for b, k, s in zip(z["blocks"], z["kinds"], z["scales"])}
    if len(strength) != len(z["blocks"]):
        raise ValueError("a place stands twice")
    blocks = parse_hybrid_layer_pattern(pattern)
    # the checkpoint's numbers: a dense FFN is a sublayer of its own, a MoE's tensors stand under its MIXER's number (the shortcut MoE is one layer with it)
    place = {(b.mixer_sublayer, "mixer"): (b.idx, "mixer") for b in blocks}
    place.update({(b.ffn_sublayer if b.ffn == FFN_DENSE else b.mixer_sublayer, "w2" if b.ffn == FFN_DENSE else "moe"): (b.idx, "ffn")
                  for b in blocks if b.ffn != FFN_NONE})
    norms: Dict[tuple, Dict[str, float]] = {}
    with open(os.path.join(edit, "bake-stats.txt"), encoding="utf-8") as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            kind, name = WEIGHTS[m[2]]
            at = place.get((int(m[1]), kind if kind == "mixer" else "w2" if name == "w2" else "moe"))
            if at is None:
                raise ValueError(f"layers.{m[1]}.{m[2]}: the model's pattern has no such weight there")
            s, before, ideal = float(m[3]), float(m[4]), float(m[6])
            if abs(strength.get(at, float("nan")) - s) > 2e-3:
                raise ValueError(f"{line.strip()}: the edit says {strength.get(at)} for {at}")
            if abs(abs(1.0 - s) * before - ideal) > 0.002 * before:
                raise ValueError(f"{line.strip()}: |1 - s| x before is not ideal")
            norms.setdefault(at, {})[name] = before
    want = {(b.idx, "ffn"): {"w2"} if b.ffn == FFN_DENSE else {"shared_w2", "up_proj"} for b in blocks if b.ffn != FFN_NONE}
    half = [at for at, n in norms.items() if at[1] == "ffn" and set(n) != want[at]]
    if half:
        raise ValueError(f"ffn places with only a part of their weights: {half[:4]}")
    if set(norms) != set(strength):
        raise ValueError(f"places without a weight's figure {sorted(set(strength) - set(norms))[:4]}, figures without a place {sorted(set(norms) - set(strength))[:4]}")
    return q[:, 0] / np.linalg.norm(q[:, 0]), strength, norms


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--edit", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="abl")
    p.add_argument("--source", default="")
    p.add_argument("--max-scale", type=float, default=1.5)
    a = p.parse_args(argv)
    import torch
    from safetensors.torch import save_file

    from flliper.srt.configs.mistral_large_5 import parse_hybrid_layer_pattern
    from flliper.srt.projection.artifact import FORMAT_VERSION, TAP_SUBLAYER, read_directions, read_manifest, sha256_file

    with open(a.params, encoding="utf-8") as f:
        params = json.load(f)
    pattern = _find(params, "hybrid_layer_pattern")
    q, strength, norms = read_edit(a.edit, pattern)
    if int(params["dim"]) != len(q):
        raise SystemExit(f"Q has {len(q)}, the model {params['dim']}")
    os.makedirs(a.out, exist_ok=True)
    tf = os.path.join(a.out, "directions.safetensors")
    save_file({"shared": torch.from_numpy(q.copy()).to(torch.float32)}, tf)
    doc = {
        "format_version": FORMAT_VERSION,
        "projection": {"name": a.name, "tap_point": TAP_SUBLAYER, "compute_dtype": "float32", "default_strength": 0.0, "max_scale": a.max_scale, "steps": [0.25, 0.5]},
        "model": {"architecture": "MistralLarge5ForCausalLM", "hidden_size": len(q), "layer_count": len(parse_hybrid_layer_pattern(pattern))},
        "calibration": {"method": "published-rank-1-edit-v1", "source": a.source, "edit_digest": sha256_file(os.path.join(a.edit, "abliteration-edit.npz"))},
        "layers": [{"layer": b, "site": s, "tensor": "shared", "directions": 1, "reference_strength": round(g, 6), "row_norms": norms[(b, s)], "validated_formats": []}
                   for (b, s), g in sorted(strength.items())],
        "artifacts": {"tensor_file": "directions.safetensors", "tensor_sha256": sha256_file(tf)},
    }
    mf = os.path.join(a.out, "manifest.json")
    with open(mf, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    m = read_manifest(mf)
    read_directions(m)
    n = {s: sum(1 for x in m.layers if x.site == s) for s in ("mixer", "ffn")}
    print(f"{mf}: {n['mixer']} mixer + {n['ffn']} ffn places of {m.layer_count} blocks, strengths {min(strength.values()):.2f} .. {max(strength.values()):.2f}, "
          f"hash {m.content_hash[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
