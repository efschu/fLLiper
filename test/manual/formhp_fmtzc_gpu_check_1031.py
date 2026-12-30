# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 (3/n) GPU check: the format paths that replace the refusals, on a card. Not a test (no GPU in CI).

Run by the GPU holder on a 3080 (device 1), image flliper:0.1.0-formb218-cu130 (sgl-kernel ggml_moe_a8 + the IQ-MMQ JIT):

  docker run --rm --gpus device=1 -v /srv/flliper:/srv/flliper -e PYTHONPATH=/srv/flliper/wt-fl-coldh2d-1031/python \\
    flliper:0.1.0-formb218-cu130 python3 /srv/flliper/wt-fl-coldh2d-1031/test/manual/formhp_fmtzc_gpu_check_1031.py

One JSON line per check; "ok" is the verdict. Checks:
  A grouped_vs_door   kernel_impl/grouped_gpu.py on the card vs the AVX2 door (grouped_cpu.expert_forward + the tier's fma combine)
                      per descriptor: bit-equal share (claim: 1.0 -- the kernel ports the door op for op), max rel
  B grouped_zc_mapped the same kernel over a MAPPED STRIDED view of page-locked host rows (the zero-copy assist) vs a device copy:
                      torch.equal (reading over the link must not change a bit)
  C gguf_zc_mapped    gguf_arena.masked_moe(strided=True) over mapped strided host rows vs a device copy (strided=True): torch.equal;
                      and vs the arena's normal call on the contiguous copy at a prefill size (mmq both): torch.equal
  D gguf_lane_skip    gguf masked_moe with dead lanes: FLLIPER_FORMHP_GGUF_LANE_SKIP=1 vs 0: torch.equal (live lanes unchanged)
"""

from __future__ import annotations

import json
import os
import time

import torch


def emit(**kw):
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(kw), flush=True)


def mapped(host: torch.Tensor, shape, strides, dev):
    from flliper.srt.layers.moe.formhp_zc import mapped_view

    return mapped_view(host.data_ptr(), shape, strides, dev)


def door(ex, x, slots, w, d):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    T, K = slots.shape
    out = torch.zeros(T, x.shape[1])
    for t in range(T):
        o = torch.zeros(x.shape[1], dtype=torch.float32)
        for k in range(K):
            s = int(slots[t, k])
            if s >= 0:
                y = gc.expert_forward(ex[s], x[t:t + 1].cpu(), d)[0]
                o = (float(w[t, k]) * y.double() + o.double()).float()  # = fmaf (exact product, one rounding)
        out[t] = o
    return out


def check_grouped(dev):
    from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc, grouped_gpu as gg

    P = "ct-pack-quantized"
    H, I, S = 512, 256, 6
    for d in (FD("int-sym", 3, 32, "float16", P), FD("int-sym", 8, 128, "bfloat16", P), FD("int-zp", 4, 32, "bfloat16", P, zp_dtype="uint8"),
              FD("int-zp", 8, 64, "float16", P, zp_dtype="uint8"), FD("fp4-e2m1", 4, 32, "float8_e8m0fnu", P),
              FD("fp8-e4m3", 8, 128, "bfloat16", P)):
        g = torch.Generator().manual_seed(7)
        ex = [gc.cpu_rows(d, gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, H, I, g))
              for _ in range(S)]
        T, K = 9, 4
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
        slots = torch.randint(-1, S, (T, K), generator=g, dtype=torch.int32)
        w = torch.rand(T, K, generator=g)
        w13 = torch.stack([e.gu for e in ex])
        w2 = torch.stack([e.down for e in ex])
        out = gg.masked_moe(x.to(dev), gg.GroupedBlkBlock(w13.to(dev), w2.to(dev), d), slots.to(dev), w.to(dev), out_fp32=True).cpu()
        ref = door(ex, x, slots, w, d)
        eq = float((out.view(torch.int32) == ref.view(torch.int32)).float().mean())
        rel = float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        emit(check="A_grouped_vs_door", desc=d.key, bit_equal=round(eq, 5), max_rel=rel, ok=eq == 1.0)
        # B: mapped strided host rows (page-locked, a gap between rows) vs the device copy
        gb, db = ex[0].gu.numel(), ex[0].down.numel()
        st = gb + db + 4096
        host = torch.zeros(S * st, dtype=torch.uint8).pin_memory()
        for r, e in enumerate(ex):
            host[r * st:r * st + gb].copy_(e.gu.reshape(-1))
            host[r * st + gb:r * st + gb + db].copy_(e.down.reshape(-1))
        gv = mapped(host, (S,) + tuple(ex[0].gu.shape), (st,) + tuple(ex[0].gu.stride()), dev)
        dv = torch.as_strided(gv, (S,) + tuple(ex[0].down.shape), (st,) + tuple(ex[0].down.stride()), gv.storage_offset() + gb)
        om = gg.masked_moe(x.to(dev), gg.GroupedBlkBlock(gv, dv, d), slots.to(dev), w.to(dev), out_fp32=True).cpu()
        emit(check="B_grouped_zc_mapped", desc=d.key, equal=bool(torch.equal(om, out)), ok=bool(torch.equal(om, out)))


def q8_rows(n, cols, g):
    nb = cols // 32
    dd = (torch.rand(n, nb, generator=g) * 0.02 + 0.001).to(torch.float16).view(torch.uint8).view(n, nb, 2)
    q = torch.randint(-127, 128, (n, nb, 32), generator=g, dtype=torch.int8).view(torch.uint8)
    return torch.cat([dd, q], dim=2).reshape(n, nb * 34)


def check_gguf(dev):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    H, I, S = 2560, 640, 8
    g = torch.Generator().manual_seed(3)
    gu = torch.stack([q8_rows(2 * I, H, g) for _ in range(S)])
    dn = torch.stack([q8_rows(H, I, g) for _ in range(S)])
    gb, db = gu[0].numel(), dn[0].numel()
    st = gb + db + 8192
    host = torch.zeros(S * st, dtype=torch.uint8).pin_memory()
    for r in range(S):
        host[r * st:r * st + gb].copy_(gu[r].reshape(-1))
        host[r * st + gb:r * st + gb + db].copy_(dn[r].reshape(-1))
    gv = mapped(host, (S, 2 * I, gu.shape[2]), (st, gu.shape[2], 1), dev)
    dv = torch.as_strided(gv, (S, H, dn.shape[2]), (st, dn.shape[2], 1), gv.storage_offset() + gb)
    dev_blk = GA.GgufArenaBlock(w2=dn.to(dev), t1=8, t3=8, t2=8, w13=gu.to(dev))
    map_blk = GA.GgufArenaBlock(w2=dv, t1=8, t3=8, t2=8, w13=gv)
    for T, K, label in ((2, 8, "decode"), (96, 8, "prefill")):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        ids = torch.randint(-1, S, (T, K), generator=g, dtype=torch.int32).to(dev)
        w = torch.rand(T, K, generator=g).to(dev)
        a = GA.masked_moe(x, map_blk, ids, w, out_fp32=True, strided=True)
        b = GA.masked_moe(x, dev_blk, ids, w, out_fp32=True, strided=True)
        emit(check="C_gguf_zc_mapped", shape=label, equal=bool(torch.equal(a, b)), ok=bool(torch.equal(a, b)))
        if label == "prefill":
            c = GA.masked_moe(x, dev_blk, ids, w, out_fp32=True)  # the arena's normal call (mmq at m > 64)
            emit(check="C_gguf_strided_vs_arena", equal=bool(torch.equal(a, c)), ok=bool(torch.equal(a, c)))
            os.environ["FLLIPER_FORMHP_GGUF_LANE_SKIP"] = "0"
            off = GA.masked_moe(x, dev_blk, ids, w, out_fp32=True)
            os.environ["FLLIPER_FORMHP_GGUF_LANE_SKIP"] = "1"
            emit(check="D_gguf_lane_skip", equal=bool(torch.equal(off, c)), max_abs=float((off - c).abs().max()),
                 ok=bool(torch.equal(off, c)))


def main():
    dev = torch.device("cuda", 0)
    emit(check="card", name=torch.cuda.get_device_name(dev), cc=list(torch.cuda.get_device_capability(dev)), ok=True)
    for fn in (check_grouped, check_gguf):
        try:
            fn(dev)
        except Exception as exc:  # noqa: BLE001 -- the error IS the result
            emit(check=fn.__name__, ok=False, error=f"{type(exc).__name__}: {str(exc)[:500]}")


if __name__ == "__main__":
    main()
