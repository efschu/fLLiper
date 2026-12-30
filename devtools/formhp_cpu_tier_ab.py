# SPDX-License-Identifier: Apache-2.0
"""A/B sweep of the CPU-tier knobs (formhp-r): interleaved rounds, best p10 GB/s per (config, experts x T) cell.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=python python3 devtools/formhp_cpu_tier_ab.py \
      --cfg pf0:prefetch_bytes=0 --cfg pf1024:prefetch_bytes=1024 --cells 1x4,4x4 --rounds 3 [--one-ccd] [--smt]

Configs are built once and measured round-robin per round (a shared host drifts; interleaving keeps the comparison fair).
Reported per cell: best-of-rounds p10 GB/s (least-disturbed) and, in brackets, best-of-rounds median GB/s. Also prints the
host loadavg: on a loaded host the median is dominated by descheduling of the pinned workers, p10 is the capability.
"""
import argparse
import os

from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_cpu_tier_bench as B

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", action="append", required=True, help="label:knob=int,knob=int (empty knobs = defaults), e.g. pf1024:prefetch_bytes=1024,r1_min_nt=3")
ap.add_argument("--cells", default="1x1,1x4,4x4", help="experts x tokens, comma separated")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--copies", type=int, default=96)
ap.add_argument("--gap-us", type=int, default=0, help="idle before every timed call (decode-window cadence; workers may sleep)")
ap.add_argument("--one-ccd", action="store_true")
ap.add_argument("--smt", action="store_true")
a = ap.parse_args()
e, _ = B._expert()
usable = [c for c in T.detect_ccds() if set(os.sched_getaffinity(0)) & set(c.physical)]
if a.one_ccd:
    usable = usable[:1]
def _parse(c):
    lab, _, kv = c.partition(":")
    return lab, {k.split("=")[0]: int(k.split("=")[1]) for k in kv.split(",") if k}


cfgs = [_parse(c) for c in a.cfg]
cells = [tuple(map(int, c.split("x"))) for c in a.cells.split(",")]
tiers = {lab: T.CpuTier(ccds=usable, smt=a.smt, knobs=kn) for lab, kn in cfgs}
best = {}
for _ in range(a.rounds):
    for lab, _kn in cfgs:
        for n, nt in cells:
            gm, gb, _med, _p10 = B.matrix_one(tiers[lab], e, n, nt, a.copies, 5, a.gap_us)
            b = best.setdefault((lab, n, nt), [0.0, 0.0])
            b[0], b[1] = max(b[0], gb), max(b[1], gm)
for lab, _kn in cfgs:
    print(f"{lab:<24} " + " ".join(f"E{n}T{nt}:{best[(lab, n, nt)][0]:5.1f}({best[(lab, n, nt)][1]:4.1f})" for n, nt in cells)
          + f"  gap {a.gap_us}us thr {tiers[lab].capacity().threads} ccds {[c.index for c in usable]} load {B.loadavg()}", flush=True)
for t in tiers.values():
    t.close()
