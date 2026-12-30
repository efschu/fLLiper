# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 micro bench: what a PFHYB miss rescue costs on the copy engine, old path vs side call.

Not a test (no GPU in CI). One card, ~2 GB pinned host + ~1.5 GB VRAM. Run ONLY with the GPU lock free and on a 3080:

  [ -e /tmp/GPULOCK ] || flock /tmp/q1_gpu.lock ssh -n host \\
    "docker run --rm --gpus device=1 -v /srv/flliper:/srv/flliper $IMG \\
     python3 /srv/flliper/wt-fl-coldh2d-1031/test/manual/formhp_coldh2d_side_bench_1031.py"

  IMG = any image with torch + CUDA, e.g. the NF image: docker inspect -f '{{.Config.Image}}' flliper-nf-formb

What it measures (expert = 2764800 B = gate/up 1843200 + down 921600, the NVFP4 cold row of the NF model; formb214 averages):
  * link   : GB/s of the ring's look-ahead alone (8 groups x 32 experts on one copy stream, per-expert copies from pinned memory)
  * old    : the rescue's wave (19 experts) queued on the SAME copy stream behind that look-ahead, then the look-ahead copied a
             SECOND time (``_drop_ahead_after`` + re-prefetch) -- ms until the rescue wave is usable (the compute stream's stall)
             and the copy engine's total busy ms
  * side   : the rescue's wave on its own copy stream while the look-ahead runs -- ms until usable, busy ms of both
Expected (link ~22 GB/s on the 5090, ~23 GB/s a 3080 alone): old stall ~ look-ahead time (~0.7 GB / 22 GB/s ~ 32 ms) + rescue
(~2.4 ms); side stall ~ rescue alone on a shared link (~3-5 ms); old busy ~2x the look-ahead. Prints one JSON line per scenario.
"""

from __future__ import annotations

import json
import time

import torch

EXPERT_GU, EXPERT_DN = 1843200, 921600
GROUPS, WAVE, RESCUE, REPS = 8, 32, 19, 20


def main() -> None:
    dev = torch.device("cuda", 0)
    name = torch.cuda.get_device_name(dev)
    n_host = GROUPS * WAVE + RESCUE
    gu_h = torch.empty((n_host, EXPERT_GU), dtype=torch.uint8).pin_memory()
    dn_h = torch.empty((n_host, EXPERT_DN), dtype=torch.uint8).pin_memory()
    ring = [(torch.empty((WAVE, EXPERT_GU), dtype=torch.uint8, device=dev),
             torch.empty((WAVE, EXPERT_DN), dtype=torch.uint8, device=dev)) for _ in range(GROUPS)]
    side = (torch.empty((16, EXPERT_GU), dtype=torch.uint8, device=dev),
            torch.empty((16, EXPERT_DN), dtype=torch.uint8, device=dev))
    copy_s, side_s = torch.cuda.Stream(dev), torch.cuda.Stream(dev)

    def look_ahead(stream):
        with torch.cuda.stream(stream):
            for g in range(GROUPS):
                for j in range(WAVE):
                    r = g * WAVE + j
                    ring[g][0][j].copy_(gu_h[r], non_blocking=True)
                    ring[g][1][j].copy_(dn_h[r], non_blocking=True)

    def rescue(stream, bufs, first):
        with torch.cuda.stream(stream):
            for j in range(RESCUE):
                b = bufs if bufs is side else ring[0]
                k = j % int(b[0].shape[0])
                b[0][k].copy_(gu_h[first + j], non_blocking=True)
                b[1][k].copy_(dn_h[first + j], non_blocking=True)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
        return ev

    def run(kind):
        torch.cuda.synchronize(dev)
        t0 = torch.cuda.Event(enable_timing=True)
        t0.record(torch.cuda.current_stream(dev))
        copy_s.wait_stream(torch.cuda.current_stream(dev))
        side_s.wait_stream(torch.cuda.current_stream(dev))
        if kind == "link":
            look_ahead(copy_s)
            ready = torch.cuda.Event(enable_timing=True)
            ready.record(copy_s)
        elif kind == "old":
            look_ahead(copy_s)
            ready = rescue(copy_s, ring[0], GROUPS * WAVE)
            look_ahead(copy_s)  # the dropped look-ahead copied again
        else:
            look_ahead(copy_s)
            ready = rescue(side_s, side, GROUPS * WAVE)
        end_c = torch.cuda.Event(enable_timing=True)
        end_c.record(copy_s)
        end_s = torch.cuda.Event(enable_timing=True)
        end_s.record(side_s)
        torch.cuda.synchronize(dev)
        return t0.elapsed_time(ready), max(t0.elapsed_time(end_c), t0.elapsed_time(end_s))

    look_bytes = GROUPS * WAVE * (EXPERT_GU + EXPERT_DN)
    for kind in ("link", "old", "side"):
        run(kind)  # warm
        st, busy = zip(*(run(kind) for _ in range(REPS)))
        st, busy = sorted(st), sorted(busy)
        out = {"card": name, "scenario": kind, "ready_ms_p50": round(st[len(st) // 2], 2),
               "ready_ms_p90": round(st[int(len(st) * 0.9)], 2), "busy_ms_p50": round(busy[len(busy) // 2], 2),
               "look_ahead_gb": round(look_bytes / 1e9, 3), "rescue_experts": RESCUE, "reps": REPS,
               "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if kind == "link":
            out["link_gbps"] = round(look_bytes / 1e9 / (out["ready_ms_p50"] / 1e3), 2)
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
