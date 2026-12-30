# SPDX-License-Identifier: Apache-2.0
"""formhp-grpcpu-1031: microbench of the CPU tier's expert kernels through the SAME engine entry (formhp_group_bench):
NVFP4 (kernel 2, W4A16, the pool kernel) vs the grouped kernel (kernel 4 external rows; default AWQ int-zp 4b g32 bf16),
us per expert x token-lookups, 1 .. N threads, DRAM-streaming (copies >> L3) and L3-warm (1 expert, compute ceiling).

  nice -n 19 taskset -c 8-11 env CUDA_VISIBLE_DEVICES= PYTHONPATH=python python devtools/formhp_grouped_cpu_bench.py [--threads 1,4]
"""
from __future__ import annotations

import argparse
import ctypes
import os
import statistics

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier  # noqa: E402

N_EMBD, N_FF = 2560, 640   # the Qwen3.8-Flash-Next experts (NVFP4 and AWQ checkpoints alike)
AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")


def nvfp4_expert():
    g = torch.Generator().manual_seed(0)
    mk = lambda n, kk: (torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g),  # noqa: E731
                        (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn), 0.0021)
    return k.expert_from_native_projections(mk(N_FF, N_EMBD), mk(N_FF, N_EMBD), mk(N_EMBD, N_FF))


def grouped_expert(d=AWQ):
    g = torch.Generator().manual_seed(0)
    recs = [gc.synthetic_record(d, r, c, g) for r, c in ((N_FF, N_EMBD), (N_FF, N_EMBD), (N_EMBD, N_FF))]
    return gc.cpu_rows(d, *recs)


def time_one(tier, e, n_per, nt, copies, reps):
    """C-timed per-call (n_per distinct experts x nt tokens, one layer's cold union) -> median / best (us)."""
    nb = max(copies // n_per, 8)
    placed = tier.place([e] * (nb * n_per))
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(nt, e.n_embd, generator=g) for _ in range(nb)]
    outs = [torch.empty(nt, e.n_embd) for _ in range(n_per * nb)]
    items = (k.Item * (nb * n_per))()
    for b in range(nb):
        for j in range(n_per):
            i, p = b * n_per + j, placed[b * n_per + j]
            items[i].gu, items[i].down, items[i].x, items[i].out = p.gu.data_ptr(), p.down.data_ptr(), xs[b].data_ptr(), outs[i].data_ptr()
            items[i].sg, items[i].su, items[i].sd = p.sg, p.su, p.sd
            items[i].n_embd, items[i].n_ff, items[i].nt, items[i].pad = p.n_embd, p.n_ff, nt, k.fmt_word(p)
    res = (ctypes.c_double * (2 * nb))()
    if k.lib().formhp_group_bench(tier.group_handle, items, n_per, nb, reps, res, 0) != 0:
        raise RuntimeError("bench run failed")
    best = sorted(res[2 * b] for b in range(nb))
    mean = sorted(res[2 * b + 1] for b in range(nb))
    return mean[nb // 2] / 1e3, best[nb // 10] / 1e3


def select(fmt):
    if fmt == "nvfp4":
        E.set_current(None)
        k._reset_tier_kernel_for_tests()
        return nvfp4_expert(), k.KERNEL_W4A16
    E.set_current(G.GROUPED.ops.entry_for(AWQ))
    k._reset_tier_kernel_for_tests()
    kk = k.tier_kernel()
    assert kk == k.KERNEL_EXT, k.tier_kernel_why()
    return grouped_expert(), kk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--copies", type=int, default=96)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--nts", default="1,4,8")
    ap.add_argument("--fmts", default="nvfp4,grouped")
    a = ap.parse_args()
    nts = [int(x) for x in a.nts.split(",")]
    print(f"expert {N_EMBD}x{N_FF}; affinity {sorted(os.sched_getaffinity(0))}; copies {a.copies}")
    print(f"{'fmt':8} {'thr':>3} {'T':>2} {'E':>2} | {'stream us/call':>14} {'us/exp':>8} {'us/exp/tok':>10} {'GB/s':>6} | {'warm us/exp':>11}")
    for thr in [int(x) for x in a.threads.split(",")]:
        for nt in nts:
            for n_per in (1, 4):
                row = {}
                for _ in range(a.rounds):   # alternate formats per round: host noise hits both alike
                    for fmt in a.fmts.split(","):
                        e, kk = select(fmt)
                        with CpuTier(threads_per_ccd=thr, knobs={"kernel": kk}) as tier:
                            m, _b = time_one(tier, e, n_per, nt, a.copies, a.reps)
                            if n_per == 1:
                                _, wb = time_one(tier, e, 1, nt, 1, 40)
                            else:
                                wb = float("nan")
                        row.setdefault(fmt, []).append((m, wb, e.nbytes()))
                for fmt, v in row.items():
                    m = statistics.median(x[0] for x in v)
                    wb = min(x[1] for x in v)
                    nbytes = v[0][2]
                    print(f"{fmt:8} {thr:>3} {nt:>2} {n_per:>2} | {m:14.1f} {m / n_per:8.1f} {m / n_per / nt:10.1f} {n_per * nbytes / (m * 1e3):6.2f} | {wb:11.1f}", flush=True)


if __name__ == "__main__":
    main()
