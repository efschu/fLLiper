"""Microseconds on the card of every launch of a DeepSeek-V4.1 block in a decode round, with weights of the real shapes and random bits (a packed product costs the same whatever its bits say).
    python ds41_block_times.py [tokens ...]"""
import os
import sys
import types

os.environ["TRITON_INTERPRET"] = "0"
import torch

from flliper.srt.expfmt.kernel_impl import exl3_cuda
from flliper.srt.layers.quantization import exl3 as X
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models.deepseek_v41_server import _Trunk

dev = torch.device("cuda:0")
t, g = _Trunk(types.SimpleNamespace(), dev), torch.Generator().manual_seed(1)
SH = {"wq_a": (5120, 1280), "wkv": (5120, 512), "wq_b": (1280, 32768), "wo_b": (8192, 5120), "w1": (5120, 2304), "w3": (5120, 2304), "w2": (2304, 5120), **{f"o{i}": (4096, 1024) for i in range(8)}}
for n, (k, m) in SH.items():
    t.put(n + ".trellis", torch.randint(-32768, 32768, (k // 16, m // 16, 80), dtype=torch.int16, generator=g))
    t.put(n + ".suh", (torch.randn(k, generator=g) * 0.1 + 1).half()), t.put(n + ".svh", (torch.randn(m, generator=g) * 0.001 + 0.01).half())
ext, all_sms = exl3_cuda.ext(), X.gemm_force_sms(dev)


def us(f, n=40):
    """In a recorded graph, one behind the other, as a round runs them: launched one by one from Python they all take the 15 to 40 us of their launch."""
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            f()
    g.replay()
    torch.cuda.synchronize()
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return a.elapsed_time(e) * 1e3 / n / 5


def gemm(name, x, sms):
    p = t.packed[name]
    y = torch.empty((x.shape[0], p["trellis"].shape[1] * 16), dtype=torch.float32, device=dev)
    ext.exl3_gemm(x, p["trellis"], y, p["suh"], torch.empty_like(x), p["svh"], -1, False, True, sms)
    return y


for T in [int(a) for a in sys.argv[1:]] or [1, 3, 6]:
    r = lambda *s: torch.randn(s, device=dev)  # noqa: E731
    h, pre, x, x16, w = r(T, 4, 5120), r(T, 4), r(T, 5120), r(T, 5120).half(), r(5120)
    fn, sc, base, post, comb = r(24, 20480), r(3), r(24), r(T, 4), r(T, 4, 4)
    q, near, own, pick = r(T, 64, 512), r(133, 512), r(T, 512, 512), torch.randint(0, 4000, (T, 512), device=dev)
    cs, pos, seen, sink = (r(T, 32), r(T, 32)), torch.arange(500, 500 + T, device=dev), torch.full((T,), 4000, device=dev), r(64)
    table = torch.randint(0, 100, (4096, 288), dtype=torch.uint8, device=dev)
    gate, bias = r(384, 5120), r(384)
    a_, b_ = q @ near.T, q @ own.transpose(1, 2)
    rows = [
        ("read_rms", 2, lambda: K.read_rms(h, pre, w, 1e-6)), ("mix_in", 2, lambda: K.mix_in(h.flatten(1), fn, 1e-6)), ("hc_mix", 2, lambda: K.hc_mix(r24, sc, base, 4, 20, 1e-6)),
        ("write", 2, lambda: K.write(x, h, post, comb)),
        ("wq_a|wkv gebuendelt", 1, lambda: t.many(("wq_a", "wkv"), x16)), ("rms16 1280", 1, lambda: K.rms16(q1, w[:1280], 1e-6)),
        ("wq_b alle SM", 1, lambda: gemm("wq_b", q16, all_sms)), ("wq_b Sucher", 0, lambda: gemm("wq_b", q16, 0)),
        ("rows q", 1, lambda: K.rows(q.reshape(-1, 512), turn=cs, rope_dim=64, per=64)), ("rows kv", 1, lambda: K.rows(kv, w[:512], 1e-6, cs, 64, quant=True)),
        ("take", 0.2, lambda: K.take(table, pick, 16)), ("q @ near", 1, lambda: q @ near.T), ("q @ own", 0, lambda: q @ own.transpose(1, 2)),
        ("probs", 1, lambda: K.probs(a_, b_, pos, pick, seen, sink, 0.04, 128)), ("a @ near", 1, lambda: a_ @ near), ("baddbmm own", 0, lambda: torch.baddbmm(q, b_, own)),
        ("rows o", 1, lambda: K.rows(q.reshape(-1, 512), turn=cs, rope_dim=64, per=64, back=True, quant=True)), ("o umstellen", 1, lambda: q.reshape(T, 8, -1).transpose(0, 1).half().contiguous()),
        ("wo_a x 8 gebuendelt", 1, lambda: t.each(tuple(f"o{i}" for i in range(8)), o16)), ("cat", 1, lambda: torch.cat(list(oa.unbind(0)), -1)),
        ("wo_b alle SM", 1, lambda: gemm("wo_b", ob, all_sms)), ("wo_b Sucher", 0, lambda: gemm("wo_b", ob, 0)),
        ("gate", 0, lambda: x @ gate.T), ("score neu", 1, lambda: K.score(x, gate)), ("match neu", 1, lambda: K.match(q, own)), ("gather neu", 1, lambda: K.gather(oo, b_, own)), ("route", 1, lambda: K.route(sg, bias, 6, 1.5)),
        ("w1|w3 gebuendelt", 1, lambda: t.many(("w1", "w3"), x16)), ("gated", 1, lambda: K.gated(gu, gu, 10.0)), ("w2 alle SM", 1, lambda: gemm("w2", g16, all_sms)), ("w2 Sucher", 0, lambda: gemm("w2", g16, 0)),
    ]
    oo = r(T, 64, 512)
    from flliper.srt.layers.moe import formhp_ram_share as RS

    R, E = 237, 384
    slots, ids, tiers = torch.where(torch.rand((T, 6), device=dev) < 0.1, 5, -1).int(), torch.randint(0, E, (T, 6), device=dev).int(), torch.randint(0, 6, (E,), device=dev, dtype=torch.uint8)
    okr, takes, seat, flag = torch.ones(R, dtype=torch.int8, device=dev), torch.ones(64, dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    wb, rnd, words = torch.rand((T, 6), device=dev).view(torch.int32), torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros((64, 40), dtype=torch.int64, device=dev)

    def deal():
        RS._deal_kernel[(1,)](slots, wb, ids, T * 6, R, tiers, okr, takes, seat, flag, torch.empty_like(slots), torch.empty_like(wb), rnd, words, 3, 40, NP=64, NTP=256, MOST=63, Z=4, RING=64)

    def own_():
        RS._own_kernel[(1,)](slots, T * 6, R, okr, takes, flag, torch.empty_like(slots), torch.empty_like(slots), rnd, words, 3, 40, NP=64, NTP=256, MOST=63, Z=2, RING=64)

    rows += [("RAM-Verteilung Partner", 1, deal), ("RAM-Verteilung 5090", 1, own_)]
    r24, q1, q16, kv, o16, oa, ob, sg, gu, g16 = r(T, 24), r(T, 1280), r(T, 1280).half(), r(T, 512), r(8, T, 4096).half(), r(8, T, 1024).half(), r(T, 8192).half(), r(T, 384), r(T, 2304), r(T, 2304).half()
    got = [(n, c, us(f)) for n, c, f in rows]
    print(f"\n{T} Token: {sum(c * u for _n, c, u in got):.0f} us je Schicht, {sum(c * u for _n, c, u in got) * 40 / 1e3:.1f} ms je Runde")
    for n, c, u in sorted(got, key=lambda v: -v[2] * (v[1] or 0.001)):
        print(f"  {n:22s} {u:6.1f} us x {c:g}")
