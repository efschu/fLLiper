#!/usr/bin/env python3
"""S4c: DecodeWork / decode_into above T=16 (formhp_v100_experts.DECODE_WORK_MAX_TOKENS = 64; pack tile TP and fill block FB
now follow T) on a Tesla V100.

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-1106/tools/v100/v100_decodework_t64_check.py --device 1'

Per T in 1, 8, 16, 17, 24, 33, 48, 63, 64 and layers 0 / 24 / 47 (~100 experts each, ids with hits, foreign ids, a row without
a hit):
  (a) decode_into(work_for(T)) against the rows computed as slices of <= 16 tokens (the S4a-tested decode path): bit for bit
      when every chunk of both is 8 virtual tokens (T even); for odd T a tail chunk of 4 virtual tokens exists and the 1Cat
      raw ops round a 4-batch differently from an 8-batch (measured S4c: 1e-5 absolute, a property of the S4a chunking for
      T <= 16 as well -- the decode partial of a token depends on the co-batched tokens, deterministically) -> rel L2 < 1e-3;
  (b) a CUDA graph of decode_into(T) replayed on new inputs == eager, bit for bit;
  (c) against the prefill path (partial() for T > 16): relative L2 error within the fp16 activation class (< 2e-2), no NaN;
  (d) T = 0 / 65 refused by name.
"""
import argparse
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe", "formhp_v100_experts.py")
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
H, E, K = 2560, 512, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("formhp_v100_experts", LIB)
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    dev = torch.device("cuda", a.device)
    g = torch.Generator().manual_seed(1106)
    layers = (0, 24, 47)
    assign = {L: sorted(torch.randperm(E, generator=g)[:100].tolist()) for L in layers}
    lib = X.V100Experts(CKPT, assign, dev, log=None, negative_control=False)
    fails = []
    for T in (1, 8, 16, 17, 24, 33, 48, 63, 64):
        for L in layers:
            mine = torch.tensor(assign[L])
            ids = torch.randint(0, E, (T, K), generator=g)
            ids[:, :3] = mine[torch.randint(0, len(mine), (T, 3), generator=g)]  # hits
            for t in range(T):  # distinct ids per row
                row = list(dict.fromkeys(ids[t].tolist()))
                while len(row) < K:
                    c = int(torch.randint(0, E, (1,), generator=g))
                    if c not in row:
                        row.append(c)
                ids[t] = torch.tensor(row)
            if T > 1:
                others = torch.tensor([e for e in range(E) if e not in set(assign[L])])
                ids[T // 2] = others[torch.randperm(len(others), generator=g)[:K]]  # a row without a hit
            ids = ids.to(torch.int32).to(dev)
            w = torch.rand(T, K, generator=g) + 0.05
            w = (w / w.sum(1, keepdim=True)).to(dev)
            h = torch.randn(T, H, generator=g).bfloat16().to(dev)
            wk = lib.work_for(T)
            full = lib.decode_into(wk, L, h, ids, w).clone()
            parts = []
            for t0 in range(0, T, 16):
                t1 = min(T, t0 + 16)
                parts.append(lib.decode_into(lib.work_for(t1 - t0), L, h[t0:t1], ids[t0:t1], w[t0:t1]).clone())
            sliced = torch.cat(parts)
            rel_s = ((full - sliced).norm() / sliced.norm().clamp_min(1e-30)).item()
            if (T % 2 == 0 and not torch.equal(full, sliced)) or rel_s >= 1e-3:
                fails.append(f"T={T} L={L}: decode_into vs 16-token slices: max diff {(full - sliced).abs().max().item():.3e}, "
                             f"rel {rel_s:.2e}")
            if T > 1 and bool(full[T // 2].abs().sum() != 0):
                fails.append(f"T={T} L={L}: the row without a hit is not zero")
            # graph replay on new inputs
            hs, ids_s, ws = h.clone(), ids.clone(), w.clone()
            st = torch.cuda.Stream(dev)
            st.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(st):
                lib.decode_into(wk, L, hs, ids_s, ws)
            torch.cuda.current_stream(dev).wait_stream(st)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out = lib.decode_into(wk, L, hs, ids_s, ws)
            h2 = torch.randn(T, H, generator=g).bfloat16().to(dev)
            hs.copy_(h2)
            gr.replay()
            torch.cuda.synchronize(dev)
            eager = lib.decode_into(wk, L, h2, ids, w).clone()
            if not torch.equal(out, eager):
                fails.append(f"T={T} L={L}: graph replay != eager")
            if T > 16:
                pf = lib._prefill(L, h, ids, w)
                rel = ((full - pf).norm() / pf.norm().clamp_min(1e-30)).item()
                if not rel < 2e-2 or not bool(torch.isfinite(full).all()):
                    fails.append(f"T={T} L={L}: decode vs prefill rel L2 {rel:.3e}")
            else:
                rel = 0.0
            print(f"T={T:2d} L={L:2d}: slices bit-equal {torch.equal(full, sliced)} (rel {rel_s:.1e}), graph bit-equal {torch.equal(out, eager)}, "
                  f"vs prefill rel {rel:.2e}, tp {wk.tp} fb {wk.fb} chunks {len(wk.chunks)}", flush=True)
    for bad in (0, 65):
        try:
            X.DecodeWork(bad, dev)
            fails.append(f"DecodeWork({bad}) accepted")
        except X.V100ExpertsError as exc:
            print(f"DecodeWork({bad}) refused: {exc}")
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        return 1
    print("T64 OK: decode_into T<=64 = 16-token slices (bit-equal for even T, rel < 1e-3 for odd T), = its graph replay, "
          "within the class of the prefill path")
    return 0


if __name__ == "__main__":
    sys.exit(main())
