#!/usr/bin/env python3
"""formhp_tier_ab -- run the Form-B expert tier-numerics A/B on CPU (WP13).

Same expert through truth / Marlin-W4A16 / ggml-Q8 / native W4A4, pairwise
max rel err and cosine, as JSON. Synthetic Gaussian expert by default; the
dims default to the real NF shapes (hidden 2560, inter 640).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=python \\
      python3 devtools/formhp_tier_ab.py [--hidden 2560 --inter 640 --rows 4 --std 0.02]

Exit 0 when the gate holds, 1 when it does not (the JSON is printed either way).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.formhp_tier_numerics import expert_tier_ab, make_synthetic_expert  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hidden", type=int, default=2560)
    ap.add_argument("--inter", type=int, default=640)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--std", type=float, default=0.02, help="weight std of the synthetic expert")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    expert = make_synthetic_expert(args.hidden, args.inter, args.seed, args.std)
    g = torch.Generator().manual_seed(args.seed + 1)
    x = torch.randn(args.rows, args.hidden, generator=g)
    res = expert_tier_ab(x, expert)
    print(json.dumps(res.as_dict(), indent=1))
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
