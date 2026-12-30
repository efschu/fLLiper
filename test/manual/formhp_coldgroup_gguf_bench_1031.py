# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 GPU bench + parity: GGUF cold ring, lane skip and the grouped layer call (real gguf_arena.masked_moe).

Not a test (no GPU in CI). One card, ~1 GB VRAM. Run ONLY with the GPU lock free and on a 3080 (the image needs sgl-kernel's
ggml_moe_a8 / ggml_moe_a8_vec, i.e. the NF image):

  [ -e /tmp/GPULOCK ] || flock /tmp/q1_gpu.lock ssh -n host \\
    "docker run --rm --gpus device=1 -v /srv/flliper:/srv/flliper -e PYTHONPATH=/srv/flliper/wt-fl-coldh2d-1031/python $IMG \\
     python3 /srv/flliper/wt-fl-coldh2d-1031/test/manual/formhp_coldgroup_gguf_bench_1031.py"

Shapes of the NF GGUF checkpoint (formb218: 512 experts/layer, H=2560, I=640), ring 256 slots = 8 waves of 32, T=2048 (one
sub-chunk), K=8, Q8_0 rows (type 8, an MMQ type; synthetic valid blocks: fp16 scale + 32 int8). Scenarios:
  * wave_old   : 8 wave calls over 32 slots, dead lanes on slot 0 (FLLIPER_FORMHP_GGUF_LANE_SKIP=0) -- formb218's cold path
  * wave_skip  : 8 wave calls, dead lanes skipped (-1)
  * grouped    : ONE call over the 256-slot ring with global slot ids (the grouped layer call)
Parity: wave_old vs wave_skip bit-equal (torch.equal); grouped vs the sum of the waves allclose (fp32 sum order of the waves).
formb218 measured 1.6 ms per cold expert (cold_compute 10395 ms / 6554 experts); expected after: wave_skip ~live share of the
lanes (~5-6 % here), grouped one launch set instead of eight.
"""

from __future__ import annotations

import json
import os
import time

import torch

H, I, NE, RING, WAVE, T, K, REPS = 2560, 640, 512, 256, 32, 2048, 8, 10
Q8_0 = 8


def q8_rows(n_rows: int, cols: int, g: torch.Generator) -> torch.Tensor:
    """n_rows rows of ``cols`` values as valid Q8_0 blocks (34 B per 32 values: fp16 d + 32 int8)."""
    nb = cols // 32
    d = (torch.rand(n_rows, nb, generator=g) * 0.02 + 0.001).to(torch.float16).view(torch.uint8).view(n_rows, nb, 2)
    q = torch.randint(-127, 128, (n_rows, nb, 32), generator=g, dtype=torch.int8).view(torch.uint8)
    return torch.cat([d, q], dim=2).reshape(n_rows, nb * 34)


def main() -> None:
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    dev = torch.device("cuda", 0)
    g = torch.Generator().manual_seed(1)
    w13 = torch.stack([q8_rows(2 * I, H, g) for _ in range(RING)]).to(dev)
    w2 = torch.stack([q8_rows(H, I, g) for _ in range(RING)]).to(dev)
    big = GA.GgufArenaBlock(w2=w2, t1=Q8_0, t3=Q8_0, t2=Q8_0, w13=w13)
    waves = [GA.GgufArenaBlock(w2=w2[i * WAVE:(i + 1) * WAVE], t1=Q8_0, t3=Q8_0, t2=Q8_0, w13=w13[i * WAVE:(i + 1) * WAVE])
             for i in range(RING // WAVE)]
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    experts = torch.stack([torch.randperm(NE, generator=g)[:K] for _ in range(T)]).to(torch.int32)  # routed experts
    wts = torch.rand(T, K, generator=g).to(dev)
    gslot = torch.where(experts < RING, experts, torch.full_like(experts, -1)).to(dev)  # experts 0..255 are this ring's cold rows
    live = float((gslot >= 0).float().mean())

    def wave_calls():
        out = torch.zeros(T, H, dtype=torch.float32, device=dev)
        for i, blk in enumerate(waves):
            inw = (gslot >= i * WAVE) & (gslot < (i + 1) * WAVE)
            loc = torch.where(inw, gslot - i * WAVE, torch.full_like(gslot, -1))
            out += GA.masked_moe(x, blk, loc, wts, out_fp32=True)
        return out

    def grouped():
        return GA.masked_moe(x, big, gslot, wts, out_fp32=True)

    def timed(fn):
        fn()
        torch.cuda.synchronize(dev)
        ms = []
        for _ in range(REPS):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            o = fn()
            b.record()
            torch.cuda.synchronize(dev)
            ms.append(a.elapsed_time(b))
        return sorted(ms)[len(ms) // 2], o

    res = {}
    os.environ["FLLIPER_FORMHP_GGUF_LANE_SKIP"] = "0"
    res["wave_old"] = timed(wave_calls)
    os.environ["FLLIPER_FORMHP_GGUF_LANE_SKIP"] = "1"
    res["wave_skip"] = timed(wave_calls)
    res["grouped"] = timed(grouped)
    n_exp = RING
    for k, (ms, _o) in res.items():
        print(json.dumps({"card": torch.cuda.get_device_name(dev), "scenario": k, "ms_p50": round(ms, 2),
                          "ms_per_cold_expert": round(ms / n_exp, 4), "live_lane_share": round(live, 4), "T": T, "K": K,
                          "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), flush=True)
    a, b, c = res["wave_old"][1], res["wave_skip"][1], res["grouped"][1]
    print(json.dumps({"parity_wave_old_vs_skip_equal": bool(torch.equal(a, b)),
                      "parity_grouped_vs_waves_maxabs": float((c - b).abs().max()),
                      "parity_grouped_allclose": bool(torch.allclose(c, b, rtol=1e-4, atol=1e-3)),
                      "finite": bool(torch.isfinite(c).all())}), flush=True)


if __name__ == "__main__":
    main()
