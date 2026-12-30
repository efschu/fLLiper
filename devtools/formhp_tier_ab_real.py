#!/usr/bin/env python3
"""Run the WP13 expert tier-numerics A/B (branch wip/formhp-b-1025, formhp_tier_numerics.py) on REAL layer-0 experts.

Reports truth / Marlin-W4A16 / ggml-Q8 (global scale separate) / native W4A4 and the lossy ggml_q8_fold variant
(global scale folded into ue4m3 block scales -- NOT what the CPU tier does).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=python python3 devtools/formhp_tier_ab_real.py [--b-src DIR] [--layer 0] [--experts 0 1 2 3]

``--b-src DIR`` holds formhp_instruments.py + formhp_tier_numerics.py exported from wip/formhp-b-1025 (git show) while
that branch is not merged here.
"""
import argparse
import importlib.util
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-src")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()
    if a.b_src:
        _load("flliper.srt.formhp_instruments", os.path.join(a.b_src, "formhp_instruments.py"))
        tn = _load("flliper.srt.formhp_tier_numerics", os.path.join(a.b_src, "formhp_tier_numerics.py"))
    else:
        from flliper.srt import formhp_tier_numerics as tn
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import load_expert_projection

    def tens(r):
        c = r["weight"].view(torch.uint8)
        codes = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
        return tn.FormhpNvfp4Tensor(codes, r["weight_scale"].to(torch.float32), float(r["weight_scale_2"]))

    for ex in a.experts:
        raw = {p: load_expert_projection(a.ckpt, a.layer, ex, p) for p in ("gate_proj", "up_proj", "down_proj")}
        g, u, d = (tens(raw[p]) for p in ("gate_proj", "up_proj", "down_proj"))
        assert g.global_scale == u.global_scale, "gate/up global scales differ; fused w13 needs one"
        gu = tn.FormhpNvfp4Tensor(torch.cat([g.codes, u.codes]), torch.cat([g.scales, u.scales]), g.global_scale)
        x = torch.randn(a.rows, 2560, generator=torch.Generator().manual_seed(100 + ex))
        r = tn.expert_tier_ab(x, tn.FormhpExpertNvfp4(gu, d)).as_dict()
        print(f"layer {a.layer} expert {ex}: ok={r['ok']}")
        for p in r["pairs"]:
            print("  %-13s %-13s %-6s cos %.6f rel_l2 %.5f" % (p["a"], p["b"], p["kind"], p["cosine"], p["rel_l2"]))
        for part in ("gate_up", "down"):
            s = r["scale_fold"][part]
            print(f"  fold {part}: blocks {s['blocks']} flushed {s['flushed_to_zero']} max_rel_scale_err {s['max_rel_scale_err']:.3g}")


if __name__ == "__main__":
    main()
