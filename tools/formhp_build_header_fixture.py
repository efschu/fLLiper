#!/usr/bin/env python3
"""Build the compact checkpoint-header fixture of the Form B load-seam test (WP11c) from the REAL safetensors headers.

    python tools/formhp_build_header_fixture.py --hf dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4 --out DIR

Reads ONLY headers (8-byte length + JSON per shard; HTTP range requests against the Hub, or ``--dir`` for a local
checkpoint directory) -- no tensor bytes. Writes ``formhp_<tag>_headers.json.gz`` into DIR: every non-expert tensor
(name, dtype, shape) plus ONE template of the per-expert tensors, after verifying that every one of the
layers x experts x projections follows it (name, dtype, shape) -- 296 475 tensors collapse to ~1.6 k lines.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import re
import struct
import urllib.request

EXPERT_RE = re.compile(r"^(.*layers\.)(\d+)(\.mlp\.experts\.)(\d+)(\..*)$")


def _range(url: str, a: int, b: int) -> bytes:
    err = None
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception as exc:  # noqa: BLE001
            err = exc
    raise err  # type: ignore[misc]


def headers_hf(repo: str):
    base = f"https://huggingface.co/{repo}/resolve/main/"
    idx = json.loads(urllib.request.urlopen(base + "model.safetensors.index.json", timeout=120).read())["weight_map"]

    def one(f):
        n = struct.unpack("<Q", _range(base + f, 0, 7))[0]
        h = json.loads(_range(base + f, 8, 8 + n - 1))
        h.pop("__metadata__", None)
        return h

    with cf.ThreadPoolExecutor(4) as ex:
        for h in ex.map(one, sorted(set(idx.values()))):
            yield from h.items()


def headers_dir(path: str):
    idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    for f in sorted(set(idx.values())):
        with open(os.path.join(path, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        h.pop("__metadata__", None)
        yield from h.items()


def compact(items) -> dict:
    other, tmpl, seen = {}, {}, {}
    layers, experts = set(), set()
    for name, v in items:
        spec = [v["dtype"], v["shape"]]
        m = EXPERT_RE.match(name)
        if m is None:
            other[name] = spec
            continue
        suffix = m.group(1) + "{L}" + m.group(3) + "{E}" + m.group(5)
        if tmpl.setdefault(suffix, spec) != spec:
            raise SystemExit(f"expert tensors are not uniform: {suffix} {tmpl[suffix]} vs {spec}")
        layers.add(int(m.group(2)))
        experts.add(int(m.group(4)))
        seen[suffix] = seen.get(suffix, 0) + 1
    L, E = len(layers), len(experts)
    assert layers == set(range(L)) and experts == set(range(E)), (L, E)
    bad = {k: n for k, n in seen.items() if n != L * E}
    if bad:
        raise SystemExit(f"expert grid is not complete: {bad}")
    return {"num_layers": L, "num_experts": E, "expert_template": tmpl, "other": other}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf")
    g.add_argument("--dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="dealignai")
    a = ap.parse_args()
    data = compact(headers_hf(a.hf) if a.hf else headers_dir(a.dir))
    path = os.path.join(a.out, f"formhp_{a.tag}_headers.json.gz")
    with gzip.open(path, "wt") as fh:
        json.dump(data, fh, separators=(",", ":"), sort_keys=True)
    print(path, os.path.getsize(path), "bytes;", len(data["other"]), "plain tensors;", len(data["expert_template"]), "expert templates")


if __name__ == "__main__":
    main()
