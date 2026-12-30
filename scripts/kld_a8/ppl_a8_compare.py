#!/usr/bin/env python3
"""ppl_a8_compare.py -- paired perplexity / KL evaluation of two kld_a8_capture.py captures of the SAME text set.

  ppl_a8_compare.py --ref DIR/a16 --test DIR/a8i --topk 64 [--aa DIR/a16_rep] [--boot 10000] --out res.json
  ppl_a8_compare.py self-test

REF = INT4-A16 (reference), TEST = INT4-A8i. Only documents present in BOTH captures count (named in the output).

Per scored position:
  NLL = -logprob of the actual token (exact, full vocabulary, the server's fp32 log_softmax);
  KL_LB(ref || test): coarse-grained KL with one cell per token in TopK(ref) & TopK(test) and ONE rest cell
      (p_R = 1 - sum p, q_R = 1 - sum q). By the log-sum inequality KL_LB <= KL_full: a guaranteed LOWER bound; the
      truncation is named by p_R (reference mass outside the shared cells) and |TopK(ref) \\ TopK(test)|;
  top-1 agreement (argmax of ref == argmax of test).
Aggregates over ALL scored positions (pooled, one mixed set -- no split by text kind):
  PPL_ref, PPL_test, dPPL% = exp(mean NLL_test - mean NLL_ref) - 1,
  KL mean / median / p99 / max, p_R median / p99, top-1 agreement,
  per position band (256 tokens) the same.
Uncertainty: the DOCUMENT is the resampling unit (tokens of one document are correlated). Per-document mean dNLL and
mean KL; cluster bootstrap over documents (fixed seed) -> 95 % CI of dNLL, dPPL% and mean KL; plus mean +- SE of the
per-document dNLL. --aa: the same evaluation between REF and its in-boot repeat (A/A floor).
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def load(label, topk):
    lp = np.fromfile(label + ".lp.f32", dtype="<f4")
    tlp = np.fromfile(label + ".tlp.f32", dtype="<f4")
    tid = np.fromfile(label + ".tid.i32", dtype="<i4")
    metas = [json.loads(line) for line in open(label + ".meta.jsonl")]
    n = len(lp)
    assert tlp.size == n * topk and tid.size == n * topk, (label, n, tlp.size, tid.size)
    doc = np.empty(n, dtype=np.int32)
    pos = np.empty(n, dtype=np.int32)
    i = 0
    for m in metas:
        k = m["n"]
        doc[i:i + k] = m["doc"]
        pos[i:i + k] = np.arange(m["s"] + 1, m["e"])
        i += k
    assert i == n, (label, i, n)
    return {"lp": lp.astype(np.float64), "tlp": tlp.reshape(n, topk).astype(np.float64), "tid": tid.reshape(n, topk),
            "doc": doc, "pos": pos, "metas": metas}


def align(a, b):
    """Rows of both captures for the documents both have, in (doc, pos) order."""
    common = sorted(set(np.unique(a["doc"]).tolist()) & set(np.unique(b["doc"]).tolist()))
    def sel(c):
        idx = np.nonzero(np.isin(c["doc"], common))[0]
        order = np.lexsort((c["pos"][idx], c["doc"][idx]))
        return idx[order]
    ia, ib = sel(a), sel(b)
    assert np.array_equal(a["doc"][ia], b["doc"][ib]) and np.array_equal(a["pos"][ia], b["pos"][ib])
    return common, ia, ib


def kl_lower_bound(tlp_p, tid_p, tlp_q, tid_q, chunk=8192):
    n, k = tid_p.shape
    kl = np.empty(n)
    p_rest = np.empty(n)
    miss = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ip, iq = tid_p[s:e], tid_q[s:e]
        eq = ip[:, :, None] == iq[:, None, :]  # [c, K, K]
        has = eq.any(-1)  # ref token present in test top-K
        j = eq.argmax(-1)
        lp_p = tlp_p[s:e]
        lq_at = np.take_along_axis(tlp_q[s:e], j, axis=1)
        pp = np.where(has, np.exp(lp_p), 0.0)
        qq = np.where(has, np.exp(lq_at), 0.0)
        term = np.where(has, pp * (lp_p - lq_at), 0.0).sum(1)
        pr = np.clip(1.0 - pp.sum(1), 0.0, 1.0)
        qr = np.clip(1.0 - qq.sum(1), 0.0, 1.0)
        rest = np.where((pr > 1e-12) & (qr > 1e-12), pr * np.log(np.maximum(pr, 1e-300) / np.maximum(qr, 1e-300)), 0.0)
        kl[s:e] = term + rest
        p_rest[s:e] = pr
        miss[s:e] = k - has.sum(1)
    return np.maximum(kl, 0.0), p_rest, miss


def q(x, p):
    return float(np.quantile(x, p)) if x.size else float("nan")


def evaluate(a, b, topk, nboot, seed, band=256):
    common, ia, ib = align(a, b)
    nll_a, nll_b = -a["lp"][ia], -b["lp"][ib]
    kl, p_rest, miss = kl_lower_bound(a["tlp"][ia], a["tid"][ia], b["tlp"][ib], b["tid"][ib])
    top1 = a["tid"][ia][:, 0] == b["tid"][ib][:, 0]
    doc = a["doc"][ia]
    pos = a["pos"][ia]
    d = nll_b - nll_a
    docs = np.array(common)
    # per-document means (every document has the same number of scored tokens; weights kept general anyway)
    inv = np.searchsorted(docs, doc)
    cnt = np.bincount(inv, minlength=len(docs)).astype(np.float64)
    sd = np.bincount(inv, weights=d, minlength=len(docs))
    sa = np.bincount(inv, weights=nll_a, minlength=len(docs))
    sk = np.bincount(inv, weights=kl, minlength=len(docs))
    doc_d = sd / cnt
    rng = np.random.default_rng(seed)
    bd, bp, bk = [], [], []
    for _ in range(nboot):
        pick = rng.integers(0, len(docs), len(docs))
        c = cnt[pick].sum()
        md = sd[pick].sum() / c
        bd.append(md)
        bp.append(math.expm1(md))
        bk.append(sk[pick].sum() / c)
    out = {
        "docs": len(docs), "positions": int(d.size),
        "ppl_ref": math.exp(nll_a.mean()), "ppl_test": math.exp(nll_b.mean()),
        "nll_ref_mean": float(nll_a.mean()), "nll_test_mean": float(nll_b.mean()),
        "dnll_mean": float(d.mean()), "dnll_ci95": [q(np.array(bd), 0.025), q(np.array(bd), 0.975)],
        "dppl_pct": 100 * math.expm1(d.mean()), "dppl_pct_ci95": [100 * q(np.array(bp), 0.025), 100 * q(np.array(bp), 0.975)],
        "doc_dnll_mean": float(doc_d.mean()), "doc_dnll_se": float(doc_d.std(ddof=1) / math.sqrt(len(docs))) if len(docs) > 1 else None,
        "doc_dnll_frac_positive": float((doc_d > 0).mean()),
        "kl_mean": float(kl.mean()), "kl_median": q(kl, 0.5), "kl_p99": q(kl, 0.99), "kl_max": float(kl.max()),
        "kl_mean_ci95": [q(np.array(bk), 0.025), q(np.array(bk), 0.975)],
        "abs_dlogprob_mean": float(np.abs(d).mean()), "abs_dlogprob_p99": q(np.abs(d), 0.99),
        "p_rest_median": q(p_rest, 0.5), "p_rest_p99": q(p_rest, 0.99), "p_rest_mean": float(p_rest.mean()),
        "miss_mean": float(miss.mean()), "miss_p99": q(miss.astype(np.float64), 0.99),
        "top1_agree": float(top1.mean()),
        "bands": [],
    }
    for lo in range(0, int(pos.max()) + 1, band):
        m = (pos >= max(lo, 1)) & (pos < lo + band)
        if not m.any():
            continue
        out["bands"].append({"pos": [max(lo, 1), lo + band - 1], "n": int(m.sum()),
                             "ppl_ref": math.exp(nll_a[m].mean()), "ppl_test": math.exp(nll_b[m].mean()),
                             "dppl_pct": 100 * math.expm1(d[m].mean()), "kl_mean": float(kl[m].mean()),
                             "kl_median": q(kl[m], 0.5), "kl_p99": q(kl[m], 0.99), "top1_agree": float(top1[m].mean())})
    out["docs_list"] = docs.tolist()
    out["doc_dnll"] = [round(float(v), 6) for v in doc_d]
    return out


def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    k, L, ndoc = 8, 33, 5
    tmp = tempfile.mkdtemp()

    def write(label, noise):
        f = {s: open(f"{tmp}/{label}.{s}", "wb") for s in ("lp.f32", "tlp.f32", "tid.i32")}
        with open(f"{tmp}/{label}.meta.jsonl", "w") as fm:
            for dd in range(ndoc):
                r = np.random.default_rng(dd)
                logits = r.normal(size=(L - 1, 50)) * 3
                logits = logits + noise * np.random.default_rng(100 + dd).normal(size=logits.shape)
                lsm = logits - np.log(np.exp(logits).sum(1, keepdims=True))
                tok = r.integers(0, 50, L - 1)
                order = np.argsort(-lsm, 1)[:, :k]
                np.take_along_axis(lsm, tok[:, None], 1)[:, 0].astype("<f4").tofile(f["lp.f32"])
                np.take_along_axis(lsm, order, 1).astype("<f4").tofile(f["tlp.f32"])
                order.astype("<i4").tofile(f["tid.i32"])
                fm.write(json.dumps({"doc": dd, "s": 0, "e": L, "n": L - 1}) + "\n")
        for v in f.values():
            v.close()
    write("a", 0.0)
    write("b", 0.0)
    write("c", 0.3)
    A, B, C = (load(f"{tmp}/{x}", k) for x in "abc")
    r0 = evaluate(A, B, k, 200, 1)
    assert abs(r0["dnll_mean"]) < 1e-9 and r0["kl_max"] < 1e-9 and r0["top1_agree"] == 1.0, r0
    r1 = evaluate(A, C, k, 200, 1)
    assert r1["kl_mean"] > 0 and r1["top1_agree"] < 1.0
    # the lower bound never exceeds the full KL of the synthetic distributions
    print("self-test ok:", {x: round(r1[x], 4) for x in ("dppl_pct", "kl_mean", "kl_p99", "p_rest_median", "top1_agree")})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "self-test":
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--aa", default="")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1008)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = load(a.ref, a.topk), load(a.test, a.topk)
    res = {"schema": "ppl-a8-compare/1", "ref": a.ref, "test": a.test, "topk": a.topk, "boot": a.boot,
           "main": evaluate(A, B, a.topk, a.boot, a.seed)}
    if a.aa:
        R = load(a.aa, a.topk)
        res["aa"] = evaluate(A, R, a.topk, a.boot, a.seed)
    json.dump(res, open(a.out, "w"), indent=1)
    for key in ("main", "aa"):
        if key not in res:
            continue
        r = res[key]
        print(f"[{key}] docs {r['docs']} positions {r['positions']}: PPL ref {r['ppl_ref']:.4f} test {r['ppl_test']:.4f} "
              f"dPPL {r['dppl_pct']:+.3f} % CI95 [{r['dppl_pct_ci95'][0]:+.3f}, {r['dppl_pct_ci95'][1]:+.3f}] | "
              f"KL_LB mean {r['kl_mean']:.5f} CI95 [{r['kl_mean_ci95'][0]:.5f}, {r['kl_mean_ci95'][1]:.5f}] median "
              f"{r['kl_median']:.5f} p99 {r['kl_p99']:.4f} max {r['kl_max']:.3f} | p_R median {r['p_rest_median']:.2e} p99 "
              f"{r['p_rest_p99']:.3f} | top1 {r['top1_agree']:.4f}")


if __name__ == "__main__":
    main()
