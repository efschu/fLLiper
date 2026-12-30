# SPDX-License-Identifier: Apache-2.0
"""Making the directions of a projection (``flliper.srt.projection``) on the running server: ``FLLIPER_DS41_DIRECTION_DIR=<folder>``. A maker's switch, unset in operation.

A start takes six minutes and the server reads its manifest once. With the folder set
  * every short prompt leaves what the streams hold at its LAST token behind each block: ``tap-<n>.pt`` {"ids", "h" [blocks, streams, hidden] fp16};
  * ``live.safetensors`` {"layer_<n>": [hidden] fp32} is looked at before each prompt: a new one is copied INTO the runtime's directions. Their addresses stay, so the recorded rounds read the new ones.
    The kernel computes y - s (y . d) d: a direction of length sqrt(g) works with the strength g, one of zeros not at all;
  * ``norms.want`` asks for the weights' ``|d^T W|`` under the live directions, the figures of a manifest: ``norms.json``.
The server starts with a manifest of placeholders (:func:`placeholders`) for every block and both of its sublayers.

Fremdprojekte: the difference of the two means at the last prompt token is Arditi et al. 2024 (arXiv 2406.11717), as every maker of such weights does it; no code taken."""

from __future__ import annotations

import glob
import json
import logging
import os
from typing import Any, Dict, List

import torch

from flliper.srt import projection as _projection

logger = logging.getLogger(__name__)

ENV = "FLLIPER_DS41_DIRECTION_DIR"
SHORT = 1024
PROBE = 512


def bench(model: Any) -> Any:
    d = os.environ.get(ENV, "").strip()
    return Bench(model, d) if d and model.host else None


class Bench:
    def __init__(self, model: Any, folder: str):
        self.model, self.dir, self.seen, self.got = model, folder, 0, None
        os.makedirs(folder, exist_ok=True)
        self.n = len(glob.glob(os.path.join(folder, "tap-*.pt")))
        logger.info("DS41 directions are being made in %s: every prompt up to %d tokens leaves its streams there (%s)", folder, SHORT, ENV)

    def before(self, first: int, n: int) -> None:
        self._live()
        self.got = [] if first == 0 and n <= SHORT else None
        self.model.text.tap = self._tap if self.got is not None else None

    def _tap(self, kind: str, l: int, x: torch.Tensor) -> None:
        if kind == "h":
            self.got.append(x[-1].to(torch.float16))

    def after(self, ids: torch.Tensor) -> None:
        self.model.text.tap, got, self.got = None, self.got, None
        if not got:
            return
        path = os.path.join(self.dir, f"tap-{self.n:05d}.pt")
        torch.save({"ids": ids.cpu(), "h": torch.stack(got).cpu()}, path + ".tmp")
        os.replace(path + ".tmp", path)
        self.n += 1

    def _live(self) -> None:
        rt, path = _projection.runtime(), os.path.join(self.dir, "live.safetensors")
        try:
            at = os.stat(path).st_mtime_ns
        except OSError:
            return
        if rt is None or at == self.seen:
            return
        from safetensors.torch import load_file

        new = load_file(path)
        for (l, _site), (d, _gain) in rt.layers.items():
            x = new.get(f"layer_{l:06d}")
            d.zero_() if x is None else d.copy_(x.to(d.dtype))
        self.seen = at
        logger.info("DS41 directions: %d blocks have new ones", len(new))
        want = os.path.join(self.dir, "norms.want")
        if os.path.exists(want):
            os.remove(want)
            with open(os.path.join(self.dir, "norms.json"), "w") as f:
                json.dump(self.norms(rt), f)

    def norms(self, rt: Any) -> List[Dict[str, Any]]:
        weights, _h, _n, device, dtype = self.model.projection_weights()
        g, out = torch.Generator(device=device).manual_seed(1227), []
        for (l, site), (d, _gain) in sorted(rt.layers.items()):
            size = float(d.norm())
            if size == 0.0:
                continue
            row = {}
            for name, (cols, call) in weights[(l, site)].items():
                y = call(torch.randn((PROBE, int(cols)), generator=g, device=device, dtype=torch.float32).to(dtype))
                row[name] = float((y.float() @ (d / size)).pow(2).mean().sqrt())
            out.append({"layer": l, "site": site, "row_norms": row})
        return out


def write_artifact(folder: str, directions: Dict[int, torch.Tensor], strength: float, sites: Dict[str, Any], hidden: int, blocks: int, how: Dict[str, Any], norms: Any = ()) -> str:
    """``manifest.json`` + ``directions.safetensors`` of flliper.srt.projection.artifact. ``sites`` {"mixer": blocks, "ffn": blocks}; ``norms`` as :meth:`Bench.norms` gives them."""
    from safetensors.torch import save_file

    from flliper.srt.projection import artifact as art

    os.makedirs(folder, exist_ok=True)
    used = sorted({l for v in sites.values() for l in v})
    save_file({f"layer_{l:06d}": (directions[l] / directions[l].double().norm()).to(torch.float32).contiguous() for l in used}, os.path.join(folder, "directions.safetensors"))
    known = {(x["layer"], x["site"]): x["row_norms"] for x in norms}
    doc = {"format_version": 1, "projection": {"name": "abl", "tap_point": art.TAP_SUBLAYER, "compute_dtype": "float32", "default_strength": 0.0, "max_scale": 1.5, "steps": [0.25, 0.5]},
           "model": {"architecture": "DeepseekV41ForCausalLM", "hidden_size": int(hidden), "layer_count": int(blocks)},
           "calibration": {"method": "paired-mean-difference-neutral-pca-v1", **how},
           "layers": [{"layer": l, "site": s, "tensor": f"layer_{l:06d}", "directions": 1, "reference_strength": float(strength), "row_norms": known.get((l, s), {})}
                      for l in used for s in ("mixer", "ffn") if l in sites.get(s, ())],
           "artifacts": {"tensor_file": "directions.safetensors", "tensor_sha256": art.sha256_file(os.path.join(folder, "directions.safetensors"))}}
    path = os.path.join(folder, "manifest.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    art.read_directions(art.read_manifest(path))
    return path


def placeholders(folder: str, hidden: int = 5120, blocks: int = 40) -> str:
    g = torch.Generator().manual_seed(1)
    return write_artifact(folder, {l: torch.randn(hidden, generator=g) for l in range(blocks)}, 1.0, {"mixer": range(blocks), "ffn": range(blocks)}, hidden, blocks, {"source": "placeholders"})
