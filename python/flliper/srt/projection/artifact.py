# SPDX-License-Identifier: Apache-2.0
"""The directions of a projection: ``manifest.json`` + ``directions.safetensors`` (no code, no pickle).

The layout follows the fLLiper-free specification (docs/artifact-format.md, version 1) with one more tap point:

``attention_output_v1``
    the layer's attention output directly behind ``o_proj``, BEFORE it enters the residual streams. A model with several residual streams
    (hyper-connections) has no single post-layer residual, and an edited ``o_proj`` is reproduced exactly here:
    ``(I - g d d^T) W x = y - g (d . y) d`` with ``y = W x``.

``sublayer_output_v1``
    every sublayer's update -- ``mixer`` (attention or linear attention) and ``ffn`` (dense, or shared expert + routed sum) of a block -- directly
    before it is written into the residual streams. An edit ``W' = W - g d d^T W`` of every weight that writes them is reproduced exactly: the
    projection of a sum is the sum of the projections. A layer entry names its ``site``, and all of them may name one tensor, ``shared``.

A layer carries ONE unit direction ``d`` ([hidden], FP32) and ``reference_strength`` ``g``: strength 1.0 of a request means ``g`` of its layer
(an edited checkpoint can hold a ``g`` far above 1: the component is turned round, not only removed). ``base_row_norm`` = ``|d^T W|`` of the
unedited ``o_proj``: the loader measures it on the weights that are really loaded, so directions never land on a foreign or already edited model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List

FORMAT_VERSION = 1
TAP = "attention_output_v1"
TAP_SUBLAYER = "sublayer_output_v1"
SITES = {TAP: ("attn",), TAP_SUBLAYER: ("mixer", "ffn")}
METHODS = ("checkpoint-delta-rank-1-v1", "paired-mean-difference-neutral-pca-v1", "published-rank-1-edit-v1")
MANIFEST_MAX_BYTES = 1 << 20
TENSOR_MAX_BYTES = 256 << 20
UNIT_TOL = 1e-4
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,15}$")


class ArtifactError(ValueError):
    """The artifact cannot be used; the text says why."""


@dataclass(frozen=True)
class LayerDirection:
    layer: int
    tensor: str
    strength: float
    base_row_norm: float = 0.0      # attention_output_v1: of o_proj
    site: str = "attn"
    row_norms: tuple = ()           # sublayer_output_v1: ((weight, |d^T W|), ...) of the weights this site sums


@dataclass(frozen=True)
class Manifest:
    path: str
    name: str
    hidden_size: int
    layer_count: int
    max_scale: float
    steps: tuple
    layers: tuple
    tensor_file: str
    content_hash: str
    method: str
    tap: str = TAP


def _need(d: Any, key: str, kind: Any, where: str) -> Any:
    if not isinstance(d, dict) or key not in d:
        raise ArtifactError(f"{where}: '{key}' is missing")
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, kind):
        raise ArtifactError(f"{where}: '{key}' is {type(v).__name__}")
    return v


def _finite(v: float, where: str, lo: float, hi: float) -> float:
    v = float(v)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ArtifactError(f"{where} = {v} is not in [{lo}, {hi}]")
    return v


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def read_manifest(path: str) -> Manifest:
    """The host-side half: everything but the tensors (their digest is checked here, their values by :func:`read_directions`)."""
    if os.path.isdir(path):
        path = os.path.join(path, "manifest.json")
    if os.path.getsize(path) > MANIFEST_MAX_BYTES:
        raise ArtifactError(f"{path}: larger than {MANIFEST_MAX_BYTES} bytes")
    with open(path, "rb") as f:
        doc = json.loads(f.read())
    if _need(doc, "format_version", int, "manifest") != FORMAT_VERSION:
        raise ArtifactError(f"format_version {doc['format_version']}, this loader reads {FORMAT_VERSION}")
    proj, model = _need(doc, "projection", dict, "manifest"), _need(doc, "model", dict, "manifest")
    tap = _need(proj, "tap_point", str, "projection")
    if tap not in SITES:
        raise ArtifactError(f"tap_point {tap!r}, this loader applies {tuple(SITES)}")
    if _need(proj, "compute_dtype", str, "projection") != "float32":
        raise ArtifactError("compute_dtype must be float32")
    name = _need(proj, "name", str, "projection")
    if not _NAME.match(name):
        raise ArtifactError(f"projection name {name!r}: lower-case letters, digits, '_' (it becomes a part of the model's name)")
    if name[-1].isdigit():
        raise ArtifactError(f"projection name {name!r} ends with a digit (a strength is written behind it)")
    max_scale = _finite(proj.get("max_scale", 1.5), "projection.max_scale", 0.01, 100.0)
    steps = tuple(_finite(s, "projection.steps", 0.01, max_scale) for s in proj.get("steps", (0.25, 0.5)))
    method = _need(_need(doc, "calibration", dict, "manifest"), "method", str, "calibration")
    if method not in METHODS:
        raise ArtifactError(f"calibration.method {method!r}")
    hidden, count = _need(model, "hidden_size", int, "model"), _need(model, "layer_count", int, "model")
    layers: List[LayerDirection] = []
    for i, e in enumerate(_need(doc, "layers", list, "manifest")):
        where = f"layers[{i}]"
        n = _need(e, "layer", int, where)
        if not 0 <= n < count:
            raise ArtifactError(f"{where}: layer {n} of {count}")
        site = e.get("site", "attn")
        if site not in SITES[tap]:
            raise ArtifactError(f"{where}: site {site!r}, {tap} has {SITES[tap]}")
        if (n, site) in {(x.layer, x.site) for x in layers}:
            raise ArtifactError(f"{where}: layer {n} stands twice")
        if _need(e, "directions", int, where) != 1:
            raise ArtifactError(f"{where}: {e['directions']} directions, this loader applies one")
        if _need(e, "tensor", str, where) not in (f"layer_{n:06d}", *(("shared",) if tap == TAP_SUBLAYER else ())):
            raise ArtifactError(f"{where}: tensor {e['tensor']!r} is not layer_{n:06d}")
        g = _finite(_need(e, "reference_strength", (int, float), where), f"{where}.reference_strength", -100.0, 100.0)
        if tap == TAP:
            layers.append(LayerDirection(n, e["tensor"], g, _finite(_need(e, "base_row_norm", (int, float), where), f"{where}.base_row_norm", 1e-9, 1e9)))
        else:
            rn = _need(e, "row_norms", dict, where)
            layers.append(LayerDirection(n, e["tensor"], g, site=site, row_norms=tuple(
                (str(k), _finite(_need(rn, k, (int, float), where), f"{where}.row_norms.{k}", 1e-9, 1e9)) for k in sorted(rn))))
    if not layers:
        raise ArtifactError("no layer")
    art = _need(doc, "artifacts", dict, "manifest")
    fn = _need(art, "tensor_file", str, "artifacts")
    if os.path.basename(fn) != fn:
        raise ArtifactError("artifacts.tensor_file must lie beside the manifest")
    tf = os.path.join(os.path.dirname(os.path.abspath(path)), fn)
    if os.path.getsize(tf) > TENSOR_MAX_BYTES:
        raise ArtifactError(f"{tf}: larger than {TENSOR_MAX_BYTES} bytes")
    digest = sha256_file(tf)
    if digest != _need(art, "tensor_sha256", str, "artifacts"):
        raise ArtifactError(f"{tf}: its digest is not the manifest's")
    # what decides the numbers of a pass: the tensors, the tap, every layer's strength -- not the prose around them
    layers.sort(key=lambda x: (x.layer, x.site))
    ident = json.dumps([tap, digest, [[x.layer, x.strength, *((x.site, x.tensor) if tap != TAP else ())] for x in layers]], separators=(",", ":"))
    return Manifest(path, name, hidden, count, max_scale, steps, tuple(layers), tf, hashlib.sha256(ident.encode()).hexdigest(), method, tap)


def read_directions(m: Manifest) -> Dict[int, Any]:
    """{(layer, site): host FP32 tensor [hidden]}, checked: names, shape, dtype, finite, unit length. Entries of one tensor share it."""
    import torch
    from safetensors.torch import load_file

    got = load_file(m.tensor_file)
    want = {x.tensor for x in m.layers}
    if set(got) != want:
        raise ArtifactError(f"tensors missing {sorted(want - set(got))[:3]}, extra {sorted(set(got) - want)[:3]}")
    out: Dict[Any, Any] = {}
    for x in m.layers:
        t = got[x.tensor]
        if t.dtype != torch.float32 or tuple(t.shape) != (m.hidden_size,):
            raise ArtifactError(f"{x.tensor}: {tuple(t.shape)} {t.dtype}, wanted ({m.hidden_size},) float32")
        n = float(t.double().norm())
        if not math.isfinite(n) or abs(n - 1.0) > UNIT_TOL:
            raise ArtifactError(f"{x.tensor}: length {n}, wanted 1")
        out[(x.layer, x.site)] = t
    return out
