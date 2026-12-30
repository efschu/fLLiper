#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Form-B (WP8) KLD gate: compare two logit dumps, decide BF16 -> FP8 dense.

Reads two logits dumps (reference BF16 model vs candidate online-FP8 model)
and computes the mean KL divergence KLD(P_ref || P_cand) over rows, in
float64. This is the quality gate for decision D7 ("dense online FP8 + FP8
head default ON when the KLD gate passes").

Dump formats: ``.npy`` (numpy, [N, V] fp32/bf16) or ``.pt`` (torch.save of
a [N, V] tensor or of a dict with a ``logits`` entry). One row per logged
position; both files must have the same shape.

Decision rule (documented, thresholds CLI-configurable):
    PASS  <=>  mean_kld <= --max-kld  AND  top1_agreement >= --min-top1
Defaults: --max-kld 0.002, --min-top1 0.99.
Rationale for 0.002: the reference noise band reported by Basalt for pure
summation-order changes on this model family is -0.00016 +- 0.0012 (design
section 4.4 / risk R7). 0.002 sits at ~1.7x that sigma, so a passing run is
indistinguishable from reorder noise at this resolution; anything above it
is a real numerics delta and must be reviewed before shipping FP8 dense.
The gate says nothing about WHICH layer caused a delta -- pair it with
per-layer dumps if it trips.

Exit code: 0 on PASS, 1 on FAIL, 2 on input error. Output always contains
the machine-parsable line::

    FORMHP-KLD n=<rows> mean=<v> median=<v> p90=<v> max=<v> top1=<v> verdict=<PASS|FAIL>
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict

import numpy as np
import torch

# Guard for log(0)/softmax underflow in float64: probabilities below this
# floor are floored before the log. At 1e-12 the contribution of floored
# entries to KLD is < 1e-9 per row, far under the decision threshold.
_PROB_FLOOR = 1e-12


def load_logits(path: str) -> np.ndarray:
    """Load a logits dump as float64 [N, V]."""
    if path.endswith(".npy"):
        arr = np.load(path)
    elif path.endswith(".pt"):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            obj = obj["logits"]
        arr = obj.to(torch.float32).numpy() if isinstance(obj, torch.Tensor) else np.asarray(obj)
    else:
        raise ValueError(f"unsupported dump extension: {path}")
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"logits dump must be [N, V], got shape {arr.shape}")
    return arr.astype(np.float64)


def softmax_f64(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def row_kld(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-row KLD(P||Q) with the documented probability floor."""
    p = np.maximum(p, _PROB_FLOOR)
    q = np.maximum(q, _PROB_FLOOR)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    return (p * (np.log(p) - np.log(q))).sum(axis=1)


def evaluate(ref: np.ndarray, cand: np.ndarray, max_kld: float, min_top1: float) -> Dict:
    if ref.shape != cand.shape:
        raise ValueError(
            f"dump shapes differ: ref {ref.shape} vs cand {cand.shape}"
        )
    p = softmax_f64(ref)
    q = softmax_f64(cand)
    kld = row_kld(p, q)
    top1 = float((ref.argmax(axis=1) == cand.argmax(axis=1)).mean())
    verdict = bool(kld.mean() <= max_kld and top1 >= min_top1)
    return {
        "n_rows": int(ref.shape[0]),
        "vocab": int(ref.shape[1]),
        "mean_kld": float(kld.mean()),
        "median_kld": float(np.median(kld)),
        "p90_kld": float(np.quantile(kld, 0.90)),
        "max_kld": float(kld.max()),
        "top1_agreement": top1,
        "max_kld_threshold": float(max_kld),
        "min_top1_threshold": float(min_top1),
        "verdict": "PASS" if verdict else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref_dump", help="reference logits dump (.npy/.pt)")
    ap.add_argument("cand_dump", help="candidate logits dump (.npy/.pt)")
    ap.add_argument("--max-kld", type=float, default=0.002)
    ap.add_argument("--min-top1", type=float, default=0.99)
    ap.add_argument("--json-out", default=None, help="also write metrics JSON here")
    args = ap.parse_args(argv)

    try:
        ref = load_logits(args.ref_dump)
        cand = load_logits(args.cand_dump)
        res = evaluate(ref, cand, args.max_kld, args.min_top1)
    except (ValueError, KeyError) as e:
        print(f"FORMHP-KLD-ERROR {e}", file=sys.stderr)
        return 2

    print(
        "FORMHP-KLD n={n_rows} mean={mean_kld:.6g} median={median_kld:.6g} "
        "p90={p90_kld:.6g} max={max_kld:.6g} top1={top1_agreement:.4f} "
        "verdict={verdict}".format(**res)
    )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
