#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-exprec-1029: KLD of one expert-precision combination against the all-w4a16 reference boot, through the running server.

    dump     teacher-forced top-K log-probabilities of a FIXED token set (every position of every text) from the server's native
             /generate (return_logprob, logprob_start_len 0, top_logprobs_num K, max_new_tokens 1) -> one .npz per boot
    compare  two dumps -> mean / median / p90 / max KLD(P_ref || P_cand) over positions and top-1 agreement, printed as the
             machine line of tools/formhp_kld_gate.py ("FORMHP-KLD n=... mean=... verdict=PASS|FAIL", same thresholds:
             --max-kld 0.002, --min-top1 0.99) -- the gate the dense FP8 decision used.

The KLD is computed over the union of both top-K id sets per position; the mass outside it is one remainder bucket on each side
(a lower bound of the full-vocabulary KLD, exact as K grows; K = 20 by default). Reference = the boot with FLLIPER_FORMHP_EXPREC=0
(every card w4a16 on Marlin, the line before this branch). Same texts, same order, same tokenizer: the dump stores the token ids
and compare refuses two dumps of different ids.

    python devtools/formhp_exprec_kld.py dump --url http://127.0.0.1:30000 --out /tmp/kld_ref.npz
    python devtools/formhp_exprec_kld.py compare /tmp/kld_ref.npz /tmp/kld_w4a4.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from typing import List

import numpy as np

#: a fixed, mixed text set (prose, code, numbers, German): every position is scored
TEXTS = [
    "The quick brown fox jumps over the lazy dog. In 1969, the first humans landed on the Moon, and the world watched live.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fib(i) for i in range(12)])",
    "Die Kernfrage lautet: wie viel Genauigkeit kostet es, die Aktivierungen der Experten auf vier Bit zu runden, "
    "und lohnt sich der Tempogewinn auf der Grafikkarte?",
    "Matrix multiplication of a 2560 x 640 block with an 8-row activation tile is memory bound when the weights are read "
    "once per call; the arithmetic intensity is roughly 3.6 FLOP per byte per row.",
    "Q: What is 17 * 23? A: 17 * 23 = 391. Q: What is the derivative of x^3 sin(x)? A: 3x^2 sin(x) + x^3 cos(x).",
    "SELECT name, COUNT(*) AS n FROM orders o JOIN customers c ON o.cid = c.id WHERE o.ts > '2026-01-01' GROUP BY name "
    "ORDER BY n DESC LIMIT 10;",
]


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def dump(a) -> int:
    rows_ids: List[np.ndarray] = []
    rows_lp: List[np.ndarray] = []
    toks: List[int] = []
    for text in TEXTS:
        res = _post(a.url.rstrip("/") + "/generate", {
            "text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": a.k})
        meta = res["meta_info"] if isinstance(res, dict) else res[0]["meta_info"]
        itl = meta.get("input_token_logprobs") or []
        itop = meta.get("input_top_logprobs") or []
        for pos, top in enumerate(itop):
            if not top:
                continue   # the first position has no prediction
            ids = np.full(a.k, -1, dtype=np.int64)
            lp = np.full(a.k, -np.inf, dtype=np.float64)
            for j, ent in enumerate(top[: a.k]):
                lp[j], ids[j] = float(ent[0]), int(ent[1])
            rows_ids.append(ids)
            rows_lp.append(lp)
            toks.append(int(itl[pos][1]) if pos < len(itl) and itl[pos] else -1)
    np.savez(a.out, ids=np.stack(rows_ids), lp=np.stack(rows_lp), tok=np.array(toks, dtype=np.int64), k=a.k)
    print(f"FORMHP-EXPREC-KLD dump rows={len(rows_ids)} k={a.k} -> {a.out}")
    return 0


def _kld_row(ia, la, ib, lb) -> float:
    keys = sorted(set(int(x) for x in ia if x >= 0) | set(int(x) for x in ib if x >= 0))
    pa = {int(i): math.exp(v) for i, v in zip(ia, la) if i >= 0}
    pb = {int(i): math.exp(v) for i, v in zip(ib, lb) if i >= 0}
    ra, rb = max(1e-12, 1.0 - sum(pa.values())), max(1e-12, 1.0 - sum(pb.values()))
    # an id in one top-K but not the other: its mass on the other side is bounded by that side's smallest listed probability
    fa, fb = min(pa.values()) if pa else 1e-12, min(pb.values()) if pb else 1e-12
    kl = 0.0
    for key in keys:
        p = pa.get(key, min(fa, ra))
        q = pb.get(key, min(fb, rb))
        kl += p * math.log(max(p, 1e-12) / max(q, 1e-12))
    pr = max(1e-12, 1.0 - sum(pa.get(x, 0.0) for x in keys))
    qr = max(1e-12, 1.0 - sum(pb.get(x, 0.0) for x in keys))
    kl += pr * math.log(pr / qr)
    return max(0.0, kl)


def compare(a) -> int:
    A, B = np.load(a.ref), np.load(a.cand)
    if A["tok"].shape != B["tok"].shape or not np.array_equal(A["tok"], B["tok"]):
        print("FORMHP-KLD verdict=ERROR (the dumps are not of the same token positions)")
        return 2
    kls = np.array([_kld_row(A["ids"][r], A["lp"][r], B["ids"][r], B["lp"][r]) for r in range(A["ids"].shape[0])])
    top1 = float(np.mean(A["ids"][:, 0] == B["ids"][:, 0]))
    ok = float(kls.mean()) <= a.max_kld and top1 >= a.min_top1
    print(f"FORMHP-KLD n={len(kls)} mean={kls.mean():.6f} median={np.median(kls):.6f} p90={np.percentile(kls, 90):.6f} "
          f"max={kls.max():.6f} top1={top1:.4f} verdict={'PASS' if ok else 'FAIL'} (top-{int(A['k'])} union + remainder bucket, "
          f"ref={a.ref} cand={a.cand})")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--url", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--k", type=int, default=20)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--max-kld", type=float, default=0.002)
    c.add_argument("--min-top1", type=float, default=0.99)
    a = ap.parse_args(argv)
    return dump(a) if a.cmd == "dump" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
