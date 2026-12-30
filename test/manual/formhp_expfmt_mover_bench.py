# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030 4/n: the swap mover's conversions on a card, INT4 g128 (the format's device gathers) against NVFP4 (the
WP15 Triton layout kernels) -- bit-equality of INT4 against the per-expert reference converters, and ms per expert both ways:

  python test/manual/formhp_expfmt_mover_bench.py [--device cuda:0] [--experts 32] [--batch 8] [--reps 3]

  up   = cpu_to_marlin   (CPU-tier rows -> Marlin payloads on the card, the CPU -> card swap)
  down = slots_to_cpu    (Marlin slots on the card -> CPU-tier rows, the card -> CPU swap)
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

H, I = 2560, 640


def _time(fn, reps, dev):
    best = None
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    g = torch.Generator().manual_seed(11)
    name = torch.cuda.get_device_name(dev)
    bad = 0
    res = {}
    for fmt in (ef.INT4G128, ef.NVFP4):
        ef.set_current(fmt)
        if fmt is ef.INT4G128:
            rows = [k.synthetic_i4_expert(H, I, g) for _ in range(a.experts)]
        else:
            rows = []
            for _ in range(a.experts):
                gu = torch.randint(0, 256, (2 * I, H // 64, 36), dtype=torch.uint8, generator=g)
                dn = torch.randint(0, 256, (H, I // 64, 36), dtype=torch.uint8, generator=g)
                for t in (gu, dn):
                    t[..., :4] = torch.randint(40, 80, t[..., :4].shape, dtype=torch.uint8, generator=g)
                rows.append(k.ExpertGGML(gu, dn, 0.02, 0.02, 0.03))
        mv = sc.ExpertLayoutMover(device=dev, mode="gpu", batch=a.batch)
        mv.cpu_to_marlin(rows[: a.batch])  # warm-up (tables, Triton compile)
        t_up, pls = _time(lambda: mv.cpu_to_marlin(rows), a.reps, dev)
        blk = type(None)
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        st = {f: torch.cat([p[0][f] for p in pls], 0).to(dev) for f in pls[0][0]}
        if fmt is ef.INT4G128:
            blk = nl.MarlinExpertBlock(st["w13"], st["w2"], st["s13"], st["s2"], fmt=fmt.name)
        else:
            ex = torch.tensor([list(p[1]) for p in pls], dtype=torch.float32)
            blk = nl.MarlinExpertBlock(st["w13"], st["w2"], st["s13"], st["s2"], st["gs13"].reshape(-1, 1),
                                       st["gs2"].reshape(-1, 1), ex[:, 0].to(dev), ex[:, 1].to(dev))
        addrs = list(range(a.experts))
        mv.slots_to_cpu(blk, addrs[: a.batch])
        t_dn, back = _time(lambda: mv.slots_to_cpu(blk, addrs), a.reps, dev)
        res[fmt.name] = (t_up / a.experts * 1e3, t_dn / a.experts * 1e3, mv.why_cpu or mv.mode)
        if fmt is ef.INT4G128:
            import os

            os.environ["FLLIPER_FORMHP_SWAP_FMT_DEVICE"] = "0"
            ref = sc.ExpertLayoutMover(device=dev, mode="gpu", batch=a.batch)
            os.environ.pop("FLLIPER_FORMHP_SWAP_FMT_DEVICE")
            n_chk = min(8, a.experts)
            rp = ref.cpu_to_marlin(rows[:n_chk])
            ok_up = all(torch.equal(rp[i][0][f].reshape(-1).view(torch.uint8).cpu(),
                                    pls[i][0][f].reshape(-1).view(torch.uint8).cpu()) for i in range(n_chk) for f in rp[i][0])
            rb = ref.slots_to_cpu(blk, addrs[:n_chk])
            ok_dn = all(torch.equal(rb[i].gu, back[i].gu) and torch.equal(rb[i].down, back[i].down) for i in range(n_chk))
            for nm, ok in (("up == reference", ok_up), ("down == reference", ok_dn)):
                bad += not ok
                print(f"{'PASS' if ok else 'FAIL'} int4g128 device mover {nm} on {name}")
    for nm, (u, d, why) in res.items():
        print(f"[time] {name} {nm}: up {u:.3f} ms/expert, down {d:.3f} ms/expert ({why})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
