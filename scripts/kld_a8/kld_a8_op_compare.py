#!/usr/bin/env python3
"""kld_a8_op_compare.py -- FP4-A4 (5090) directly against FP4-A8i@sm86 (3080) on the SAME inputs, from the outputs
that kld_a8_op_nvfp4.py --save wrote on each card.

Per (layer, proxy, M) and per token row:
  d(A4, A8i) = ||y_A4 - y_A8i|| / ||ref||                 (distance of the two arms)
  e_A4, e_A8i = ||y - ref|| / ||ref||                      (each arm against the fp64 reference)
  expected if the two rounding errors are independent: sqrt(e_A4^2 + e_A8i^2)
  cos(err_A4, err_A8i) of the two error vectors (0 = independent, 1 = the same error)
Also checks that the inputs x are bit-identical on both cards and that the two fp64 references agree.
"""
import argparse
import json

import torch


def q(t, p):
    return float(torch.quantile(t, torch.tensor(p, dtype=t.dtype)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4", required=True)
    ap.add_argument("--a8", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = torch.load(a.a4)
    B = torch.load(a.a8)
    rows = []
    for key in sorted(A, key=lambda k: (int(k.split("_")[0][1:]), k.split("_")[1], int(k.split("_M")[1]))):
        ra, rb = A[key], B[key]
        assert torch.equal(ra["x"], rb["x"]), f"{key}: inputs differ between the cards"
        ref = ra["ref"].double()
        ref_gap = float(((ra["ref"].double() - rb["ref"].double()).norm(dim=1) / ref.norm(dim=1)).max())
        ya, yb = ra["y"].double(), rb["y"].double()
        n = ref.norm(dim=1)
        d = (ya - yb).norm(dim=1) / n
        ea = (ya - ref).norm(dim=1) / n
        eb = (yb - ref).norm(dim=1) / n
        exp = (ea ** 2 + eb ** 2).sqrt()
        cos = torch.nn.functional.cosine_similarity(ya - ref, yb - ref, dim=1)
        row = {"key": key, "rows": int(ref.shape[0]), "ref_gap_max": ref_gap,
               "d_mean": float(d.mean()), "d_median": q(d, 0.5), "d_p99": q(d, 0.99), "d_max": float(d.max()),
               "e_A4_mean": float(ea.mean()), "e_A8i_mean": float(eb.mean()), "indep_expect_mean": float(exp.mean()),
               "d_over_expect_mean": float((d / exp).mean()), "err_cos_mean": float(cos.mean()),
               "err_cos_max": float(cos.max())}
        rows.append(row)
        print(f"{key:>14}: d(A4,A8i) mean {row['d_mean']:.4f} med {row['d_median']:.4f} p99 {row['d_p99']:.4f} max "
              f"{row['d_max']:.4f} | e_A4 {row['e_A4_mean']:.4f} e_A8i {row['e_A8i_mean']:.4f} sqrt-sum {row['indep_expect_mean']:.4f} "
              f"| d/expect {row['d_over_expect_mean']:.3f} err-cos {row['err_cos_mean']:+.3f} | ref gap {ref_gap:.1e}")
    json.dump({"schema": "kld-a8-op-compare/1", "a4": a.a4, "a8": a.a8, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
