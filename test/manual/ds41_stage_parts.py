# SPDX-License-Identifier: Apache-2.0
"""Where a pipeline stage's time goes on ONE card, launch by launch (a reading block of DeepSeek-V4.1 and its experts): what is worth making faster.

    ds41_stage_parts.py card|v100 [seconds]

Made-up numbers in the real shapes (no launch's time hangs on what they are). A line TEIL a launch: the card's ms for one call, the median of nine behind two that warm it, and what that makes of the V100's or the 3080's
arithmetic (TFLOPS of a product) or memory (GB/s)."""
import os
import sys
import time
import types

import torch

WHAT, T0, LIMIT, TREE = sys.argv[1], time.time(), float(sys.argv[2]) if len(sys.argv) > 2 else 25.0, os.environ.get("BAUM", "/b")
sys.path.insert(0, os.path.join(TREE, "python"))
if WHAT == "v100":
    sys.path.append("/opt/venv/lib/python3.12/site-packages")
for name in ("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe", "flliper.srt.layers.quantization", "flliper.srt.models", "flliper.srt.expfmt", "flliper.srt.expfmt.kernel_impl"):
    mod = types.ModuleType(name)
    mod.__path__ = [os.path.join(TREE, "python", *name.split("."))]
    sys.modules[name] = mod
    if "." in name:
        setattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2], mod)
none = types.ModuleType("flliper.srt.projection")
none.runtime = lambda: None
sys.modules["flliper.srt.projection"] = sys.modules["flliper.srt"].projection = none
DEV = torch.device("cuda:0")


def time_of(what, run, flop=0.0, nbytes=0.0, calls=9):
    if time.time() - T0 > LIMIT:
        return None
    ms = []
    for i in range(calls + 2):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in "ab")
        torch.cuda.synchronize()
        a.record()
        run()
        b.record()
        torch.cuda.synchronize()
        if i > 1:
            ms.append(a.elapsed_time(b))
    m = sorted(ms)[len(ms) // 2]
    print(f"TEIL {what}: {m:.3f} ms" + (f" = {flop / m / 1e9:.0f} TFLOPS" if flop else "") + (f" = {nbytes / m / 1e6:.0f} GB/s" if nbytes else ""), flush=True)
    return m


def main():
    from flliper.srt.expfmt.kernel_impl import exl3_cuda, exl3_recon
    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_kernels as K
    from flliper.srt.models import deepseek_v41_prompt_attn as P
    from flliper.srt.models import deepseek_v41_streams

    P.prepare(DEV, wait=True)
    ext, H, I = exl3_cuda.ext(), 5120, 2304
    status = getattr(ext, "hgemm_f16acc_status", None)
    print("KARTE", torch.cuda.get_device_name(0), "Attention-Kern", P._LIB.get(P.kind_of(DEV)) is not None, "| Produkte summieren in fp16:", None if status is None else status(0), flush=True)
    half = lambda *s: torch.randn(s, device=DEV).mul_(0.02).half()  # noqa: E731
    bits = lambda k, n, b: torch.randint(-32768, 32767, (k // 16, n // 16, int(16 * b)), dtype=torch.int16, device=DEV)  # noqa: E731
    at = lambda ts: torch.tensor([int(t.data_ptr()) for t in ts], dtype=torch.int64, device=DEV)  # noqa: E731

    # an expert: four unpacked at once, the products over their rows, gathering and adding
    up, down, su, sv, su2, sv2 = [bits(H, I, 2.5) for _ in range(4)], [bits(I, H, 2.5) for _ in range(4)], half(H), half(I), half(I), half(H)
    w, v = torch.empty((4, H, I), dtype=torch.float16, device=DEV), torch.empty((4, I, H), dtype=torch.float16, device=DEV)
    t_up, t_down, s1, s2, s3, s4 = at(up), at(down), at([su] * 4), at([sv] * 4), at([su2] * 4), at([sv2] * 4)
    size = 4 * H * I
    time_of("4 Matrizen 5120 x 2304 entpacken, 2.5 Bit", lambda: ext.reconstruct_had_batch(w, t_up, s1, s2, 2.5, False, True), nbytes=2.3 * size)
    time_of("4 Matrizen 2304 x 5120 entpacken, 2.5 Bit", lambda: ext.reconstruct_had_batch(v, t_down, s3, s4, 2.5, False, True), nbytes=2.3 * size)
    for each in (128, 384):
        x, u, y = half(4 * each, H), half(4 * each, I), torch.empty((4 * each, H), device=DEV)
        n = [each] * 4
        time_of(f"4 mal {each} Zeilen x 5120 x 2304", lambda: ext.hgemm_ragged(x, w, u, n), flop=2.0 * each * size)
        time_of(f"4 mal {each} Zeilen x 2304 x 5120, Summe in fp32", lambda: ext.hgemm_ragged(u, v, y, n), flop=2.0 * each * size)
        time_of(f"Aktivierung {4 * each} x 2304", lambda: ext.silu_mul(u, u, u, 10.0))
    T = 24576
    x16, out = half(T, H), torch.zeros((T, H), device=DEV)
    ids, rw = torch.rand((T, 384), device=DEV).topk(6, -1).indices, torch.rand((T, 6), device=DEV).half()
    fe = ids.reshape(-1)
    tok, starts = fe.argsort(stable=True) // 6, torch.arange(4, device=DEV) * 384
    xs, count = half(1536, H), torch.full((4,), 384, device=DEV)
    time_of("Zeilen sammeln, 1536 x 5120", lambda: ext.exl3_moe_rows(x16, tok, starts, count, xs), nbytes=4.0 * 1536 * H)
    y, r = torch.rand((1536, H), device=DEV), rw.reshape(-1)[:1536]
    time_of("Summen eintragen, 1536 x 5120", lambda: out.index_add_(0, tok[:1536], y.mul_(r.float()[:, None])), nbytes=20.0 * 1536 * H)
    time_of("Summen eintragen ohne Gewicht", lambda: out.index_add_(0, tok[:1536], y), nbytes=12.0 * 1536 * H)
    time_of("Gewicht in 1536 x 2304 fp16", lambda: u.mul_(r[:, None]), nbytes=4.0 * 1536 * I)
    time_of("Zugriffe sortieren, 24576 x 6", lambda: fe.argsort(stable=True))
    tabs, n384 = [t.repeat(8) for t in (t_up, s1, s2, t_up, s1, s2, t_down, s3, s4)], torch.zeros(384, dtype=torch.int64, device=DEV).scatter_add_(0, fe, torch.ones_like(fe)).tolist()
    place = torch.where(ids < 32, ids, -1)
    ms = time_of("eine Welle: 32 Experten, 24576 Zeilen", lambda: exl3_recon.add_experts(ext, x16, place, rw, 32, I, tabs, 2.5, 2.5, True, 10.0, n384[:32], out), calls=5)
    print(f"TEIL     = {1e3 * (ms or 0) / 32:.0f} us je Experte", flush=True)
    exl3_recon.settle()
    del w, v, x16, out, ids, tok, y

    # the dense part, a range at a time
    c = types.SimpleNamespace(eps=1e-6, hc_eps=1e-6, hc_iters=20)
    for R in (2048, 4096):
        h16 = half(R, 4, H)
        h, pre, fn, scale, base = h16.float(), torch.rand((R, 4), device=DEV), torch.randn((24, 4 * H), device=DEV), torch.ones(3, device=DEV), torch.zeros(24, device=DEV)
        hyper = K.Hyper(ext)
        x, own, post, comb = hyper.mix(h, pre, fn, scale, base, c)
        time_of(f"Stroeme mischen, {R} Zeilen", lambda: hyper.mix(h, pre, fn, scale, base, c), nbytes=2 * 16.0 * R * H)
        time_of(f"Stroeme zurueckschreiben, {R} Zeilen", lambda: hyper.write(h, x, post, comb), nbytes=36.0 * R * H)
        time_of(f"Stroeme fp16 nach fp32, {R} Zeilen", lambda: h.copy_(h16), nbytes=24.0 * R * H)
        time_of(f"Stroeme fp32 nach fp16, {R} Zeilen", lambda: h16.copy_(h), nbytes=24.0 * R * H)
        small, u, weight, y16 = deepseek_v41_streams.of(DEV, wait=True), torch.ones((R, 4), device=DEV), torch.ones(H, device=DEV), half(R, H)
        if small is not None:
            time_of(f"fp16-Kern: lesen samt Norm, {R} Zeilen", lambda: small.read(h16, u, pre, fn, scale, base, weight, c), nbytes=18.0 * R * H)
            time_of(f"fp16-Kern: schreiben samt Massstab, Zuwachs fp32, {R} Zeilen", lambda: small.write(h16, u, x, post, comb), nbytes=20.0 * R * H)
            time_of(f"fp16-Kern: schreiben samt Massstab, Zuwachs fp16, {R} Zeilen", lambda: small.write(h16, u, y16, post, comb), nbytes=18.0 * R * H)
    for name, k, n in (("wq_a", 5120, 1280), ("wq_b", 1280, 32768), ("wo_b", 8192, 5120), ("w1", 5120, 2304)):
        tr, a, b, m = bits(k, n, 5), half(k), half(n), torch.empty((k, n), dtype=torch.float16, device=DEV)
        time_of(f"{name} entpacken, 5 Bit", lambda: ext.reconstruct_had_slice(m, tr, a, b, 5.0, False, True, 0), nbytes=2.6 * k * n)
        q, y = half(1024, k), torch.empty((1024, n), dtype=torch.float16, device=DEV)
        time_of(f"{name} mal 1024 Zeilen", lambda: ext.hgemm_recon(q, m, y), flop=2.0 * 1024 * k * n)
        q4, y4 = half(4096, k), torch.empty((4096, n), dtype=torch.float16, device=DEV)
        time_of(f"{name} mal 4096 Zeilen", lambda: ext.hgemm_recon(q4, m, y4), flop=2.0 * 4096 * k * n)
        del m, q, y, q4, y4
    a, m, y = half(8, 1024, 4096), half(8, 4096, 1024), torch.empty((8, 1024, 1024), dtype=torch.float16, device=DEV)
    time_of("wo_a, 8 mal 1024 Zeilen", lambda: ext.hgemm_batched(a, m, y), flop=2.0 * 8 * 1024 * 4096 * 1024)
    time_of("wo_a, 8 mal 1024 Zeilen, als Zeilen hintereinander", lambda: ext.hgemm_ragged(a.view(8 * 1024, 4096), m, y.view(8 * 1024, 1024), [1024] * 8), flop=2.0 * 8 * 1024 * 4096 * 1024)
    del a, m, y
    T, q = 1024, half(1024, 64, 512)
    angle, near, sink = torch.rand((T, 32), device=DEV) * 6, D.quant_e4m3(torch.randn((T + 200, 512), device=DEV)).half(), torch.randn(64, device=DEV)
    table, pick, seen = D.pack_rows(torch.randn((44000, 512), device=DEV)), torch.randint(0, 40000, (T, 512), device=DEV).sort(-1).values, torch.full((T,), 44000, device=DEV)
    turn = (angle.cos(), angle.sin())
    time_of("Attention-Kern, 1024 Zeilen, nur Fenster", lambda: K.attend(q, turn, 64, near, 150, sink, 512 ** -0.5, 128, 8), flop=4.0 * T * 64 * 512 * 128)
    time_of("Attention-Kern, 1024 Zeilen, Fenster und 512", lambda: K.attend(q, turn, 64, near, 150, sink, 512 ** -0.5, 128, 8, table, pick, seen), flop=4.0 * T * 64 * 512 * 640)
    x, gate, bias = torch.randn((4096, H), device=DEV), torch.randn((384, H), device=DEV), torch.zeros(384, device=DEV)
    time_of("Router-Produkt, 4096 Zeilen", lambda: x @ gate.T, flop=2.0 * 4096 * 384 * H)
    s = torch.empty((4096, 384), device=DEV)
    time_of("Router-Produkt, 4096 Zeilen, Tensorkerne", lambda: ext.hgemm_recon(x.half(), gate.half().T.contiguous(), s), flop=2.0 * 4096 * 384 * H)
    time_of("Norm, 4096 Zeilen", lambda: D.rms(x, bias.new_ones(H), 1e-6))


with torch.inference_mode():
    main()
print(f"ENDE nach {time.time() - T0:.0f} s", flush=True)
