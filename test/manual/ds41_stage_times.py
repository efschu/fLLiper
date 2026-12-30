# SPDX-License-Identifier: Apache-2.0
"""A whole reading block of DeepSeek-V4.1 on ONE card of the pipeline, dense part and all 384 experts, right and how fast.

    ds41_stage_times.py card|v100 [seconds]      (card = a 3080 or the 5090, v100 = a V100 in its own slim environment; the checkpoint is /m)

RIGHT: unpacked matrices against the format's numpy codec; 512 rows of the block, and 8 experts, against plain torch in fp32 over the same weights. A line PRUEFUNG each, "ok" or "FALSCH"; what is wrong is not timed.
HOW FAST: the block over pieces of growing width as a stage runs it: streams in fp16 with their scales where they arrived, ranges of 2 048 rows, experts in waves of 32; the streams once through fp32 and once by the
kernels that take them as they lie. A line ZEIT a width and way with the card's ms, dense and experts apart, and the most memory a piece took. Real weights of block 3; the 384 experts are 24 real ones named 16 times (4 GiB less to read, and the times do not hang on which codes they are).
The first piece is a small one (2 048 rows): the V100s do not like to start from nothing at full load."""
import json
import os
import struct
import sys
import time
import types

import torch

WHAT, T0, LIMIT = sys.argv[1], time.time(), float(sys.argv[2]) if len(sys.argv) > 2 else 55.0
CKPT, TREE, L, SOURCE = os.environ.get("MODELL", "/m") + "/", os.environ.get("BAUM", "/b"), 3, 2
WIDTHS, RANGE, WAVE, SOME, BEFORE = (2048, 8192, 20480), 2048, 32, 24, 80000
#: how the streams are computed: "fp16" = kernels that read and write them as they lie (deepseek_v41_streams), "ueber fp32" = a range widened and narrowed again (deepseek_v41_stage.Part), "fp32" = they stay wide (the host's card)
WAY, WAYS = "fp16", ("ueber fp32", "fp16")
sys.path.insert(0, os.path.join(TREE, "python"))
# the packages' own __init__ are not run: a V100's environment has not got what they want, and a handful of files is all this needs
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
KINDS = {"I16": torch.int16, "F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16, "I32": torch.int32}
HEADS = {}
with open(CKPT + "model.safetensors.index.json") as fh:
    WHERE = json.load(fh)["weight_map"]


def say(*a):
    print(*a, flush=True)


def left():
    return LIMIT - (time.time() - T0)


def raw(name):
    path = CKPT + WHERE[name]
    if path not in HEADS:
        fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        HEADS[path] = fd, 8 + n, json.loads(os.pread(fd, n, 8))
    fd, at, head = HEADS[path]
    e = head[name]
    a, b = e["data_offsets"]
    if a == b:
        return torch.empty(e["shape"], dtype=KINDS[e["dtype"]])
    buf, got = bytearray(b - a), 0
    while got < b - a:
        got += os.preadv(fd, [memoryview(buf)[got:]], at + a + got)
    return torch.frombuffer(buf, dtype=KINDS[e["dtype"]]).reshape(e["shape"])


BAD = []


def check(what, far, most):
    ok = far == far and far <= most
    if not ok:
        BAD.append(what)
    say(f"PRUEFUNG {'ok' if ok else 'FALSCH'}: {what}: Abstand {far:.2e} (erlaubt {most:.0e})")
    return ok


def distance(got, want):
    return float((got.float() - want.float()).norm() / want.float().norm())


class Clock:
    """Points on the compute stream; what lies between two of them counts for the later one's name."""

    def __init__(self):
        self.at = []
        self("")

    def __call__(self, name):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.at.append((name, e))

    def read(self):
        torch.cuda.synchronize()
        out = {}
        for (_n, a), (name, b) in zip(self.at, self.at[1:]):
            out[name] = out.get(name, 0.0) + a.elapsed_time(b)
        return out


def told(n, got, t, most, wide):
    of, experts, lanes = sum(got.values()), got["Experten"], n * 6 / 384
    say(f"ZEIT {torch.cuda.get_device_name(0)}, {n} Zeilen in Bereichen zu {wide}: Schicht {of:.0f} ms = {1e3 * of / n:.1f} us je Zeile | dicht {of - experts:.0f} ms = {1e3 * (of - experts) / n:.1f} us | "
        f"384 Experten {experts:.0f} ms = {1e3 * experts / 384:.0f} us je Experte zu {lanes:.0f} Zeilen | " + ", ".join(f"{k} {v:.0f}" for k, v in got.items() if k != "Experten")
        + f" | Speicher neben Stroemen und Gewichten {most / 2**20:.0f} MiB | Host {1e3 * t:.0f} ms")


def main():
    global RANGE
    from flliper.srt.expfmt.kernel_impl import exl3_arena, exl3_cuda, exl3_recon
    from flliper.srt.expfmt import exl3_codec as codec
    from flliper.srt.expfmt.kernel_impl.exl3_dense import PackedDense
    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_kernels as K
    from flliper.srt.models import deepseek_v41_prompt_attn as P

    free, total = torch.cuda.mem_get_info()
    say("KARTE", torch.cuda.get_device_name(0), f"frei {free / 2**30:.1f} von {total / 2**30:.1f} GiB, torch {torch.__version__}")
    P.prepare(DEV, wait=True)
    say(f"Attention-Kern: {'da' if P._LIB.get(P.kind_of(DEV)) is not None else 'FEHLT, Triton rechnet'} nach {time.time() - T0:.1f} s")
    ext, c = exl3_cuda.ext(), D.V41Config.from_dir(CKPT)
    dense, plain = PackedDense(DEV, ext), {}
    for name in WHERE:
        if name.startswith(f"layers.{L}.") and ".ffn.experts." not in name and not dense.put(name, raw(name)) and not name.endswith((".mul1", ".mcg")):
            plain[name] = raw(name).float().to(DEV)
    names = tuple(f"layers.{L}.attn.wo_a.slice.{g}" for g in range(c.groups))
    room = dense.open(names)
    rate = lambda n: float(raw(n).shape[2]) / 16.0  # noqa: E731
    first = f"layers.{L}.ffn.experts."
    k13, k2 = rate(first + "0.w1.trellis"), rate(first + "0.w2.trellis")
    three = [{w: {p: raw(f"{first}{e}.{w}.{p}").to(DEV) for p in ("trellis", "suh", "svh")} for w in ("w1", "w3", "w2")} for e in range(SOME)]
    tabs = [torch.tensor([int(three[e % SOME][w][p].data_ptr()) for e in range(c.experts)], dtype=torch.int64, device=DEV) for w in ("w1", "w3", "w2") for p in ("trellis", "suh", "svh")]
    say(f"Gewichte da nach {time.time() - T0:.0f} s: dicht gepackt {dense.bytes() / 2**20:.0f} MiB, zum Entpacken {room / 2**20:.0f} MiB, ungepackt {sum(t.numel() * 4 for t in plain.values()) / 2**20:.0f} MiB, "
        f"{SOME} Experten zu {k13} / {k2} Bit")

    # -- right: the unpacking against the codec, 5 bits and the experts' rate
    for what, p in ((f"entpackt {k13} Bit", three[0]["w1"]), ("entpackt 5 Bit", dense.packed[f"layers.{L}.attn.wkv"])):
        some = p["trellis"][:, :8].contiguous()
        want = torch.from_numpy(codec.reconstruct_weight(some.cpu().numpy(), p["suh"].cpu().numpy(), p["svh"][:128].cpu().numpy(), "mul1").astype("float32"))
        k, n = int(p["trellis"].shape[0]) * 16, int(p["trellis"].shape[1]) * 16
        got = torch.empty((k, n), dtype=torch.float16, device=DEV)
        ext.reconstruct_had_slice(got, p["trellis"], p["suh"], p["svh"], float(p["trellis"].shape[2]) / 16.0, False, True, 0)
        got = got[:, :128].cpu()
        check(what, distance(got, want if want.shape == got.shape else want.T), 3e-3)
        ptr = [torch.tensor([int(p[x].data_ptr())] * 2, dtype=torch.int64, device=DEV) for x in ("trellis", "suh", "svh")]
        both = torch.empty((2, k, n), dtype=torch.float16, device=DEV)
        ext.reconstruct_had_batch(both, *ptr, float(p["trellis"].shape[2]) / 16.0, False, True)
        check(what + ", zu mehreren", distance(both[1, :, :128].cpu(), got), 1e-6)
        del both

    get = plain.__getitem__
    text = D.V41Text(c, dense.lin, get, None, DEV, None)
    K.equip(text, dense)
    g = torch.Generator(device=DEV).manual_seed(5)
    rows, keep = BEFORE // 2 + max(WIDTHS), {}
    table = torch.cat([D.pack_rows(torch.randn((8192, c.head_dim), device=DEV, generator=g)) for _ in range(-(-rows // 8192))])
    window = D.quant_e4m3(torch.randn((c.window - 1, c.head_dim), device=DEV, generator=g))

    def picks(n):
        seen = (BEFORE + torch.arange(n, device=DEV) + 1) // 2
        return ((torch.rand((n, c.index_topk), device=DEV, generator=g) * seen[:, None]).long()).sort(-1).values

    def state():
        st = D.V41State.new(c)
        st.pos, st.window[L], st.rows[SOURCE] = BEFORE, window, table
        return st

    def experts(out, x, ids, w, some=range(c.experts), mark=lambda n: None):
        ids, w = ids.long(), w.half()
        n = torch.zeros(c.experts, dtype=torch.int64, device=DEV).scatter_add_(0, ids.reshape(-1), (w.reshape(-1) != 0).long()).tolist()
        some = list(some)
        for a in range(0, len(some), WAVE):
            wave = some[a: a + WAVE]
            place = torch.full((c.experts,), -1, dtype=torch.int64)
            place[wave] = torch.arange(len(wave))
            at = torch.tensor(wave, device=DEV)
            exl3_recon.add_experts(ext, x, place.to(DEV)[ids], w, len(wave), c.inter, [t.index_select(0, at) for t in tabs], k13, k2, True, c.limit, [n[e] for e in wave], out)
        mark("Experten")

    from flliper.srt.models import deepseek_v41_streams

    small = deepseek_v41_streams.of(DEV, wait=True)
    say("Stroeme-Kern:", "da" if small is not None else "FEHLT")

    def narrow(h, out):                                      # (deepseek_v41_stage.narrow)
        lo, hi = torch.aminmax(h, dim=-1)
        s = torch.ldexp(D._pow2_up(torch.maximum(hi, -lo).clamp_(1e-30)), torch.tensor(-15, device=h.device))
        torch.mul(h, (1.0 / s)[..., None], out=out)
        return s

    def block(h, scale, pre, st, pick, asked, some=range(c.experts), mark=lambda n: None):
        """As ``deepseek_v41_stage.Part.block``: the streams stay where they came in, :data:`WAY` says how they are computed. ``scale`` None = they are fp32."""
        n, p, out, back = int(h.shape[0]), f"layers.{L}.", None, []
        for a in range(0, n, RANGE):
            e = min(n, a + RANGE)
            here = D.dataclasses.replace(st, pos=st.pos + a)

            def read(site, a=a, e=e):
                three = [get(f"{p}hc_{site}_{k}") for k in ("fn", "scale", "base")]
                if WAY == "fp16" and small is not None and scale is not None:
                    x, own, post, comb = small.read(h[a:e], scale[a:e], pre[a:e], *three, get(f"{p}{site}_norm.weight"), c)
                    pre[a:e] = own
                    return x, small, post, comb
                f = h[a:e] if scale is None else h[a:e] * scale[a:e, :, None]
                hyper = text.hyper(f)
                if hyper is not None:
                    x, own, post, comb = hyper.mix(f, pre[a:e], *three, c)
                else:
                    own, post, comb = text.mixes(f, f"{p}hc_{site}")
                    x = text.collapse(f, pre[a:e])
                x = D.rms(x, get(f"{p}{site}_norm.weight"), c.eps)
                pre[a:e] = own
                return x, hyper, post, comb

            x, hyper, post, comb = read("attn")
            mark("Stroeme")
            y = text.attention(L, x, here, {"pick": pick[a:e]})
            st.window[L] = here.window[L]
            mark("Attention")
            write(a, e, h, scale, hyper, y, post, comb)
            x, hyper, post, comb = read("ffn")
            mark("Stroeme")
            i, w = text.route(L, x)
            mark("Router")
            if out is None:
                out, x16 = torch.empty((n, c.hidden), device=DEV), torch.empty((n, c.hidden), dtype=torch.float16, device=DEV)
                ids, weights = torch.empty((n, c.top_k), dtype=torch.int32, device=DEV), torch.empty((n, c.top_k), device=DEV)
            x16[a:e], ids[a:e], weights[a:e] = x, i if asked is None else asked[a:e], w
            out[a:e] = text.gated(p + "ffn.shared_experts.", x)
            back.append((a, e, hyper, post, comb))
            mark("gemeinsamer Experte")
        experts(out, x16, ids, weights, some, mark)
        for a, e, hyper, post, comb in back:
            write(a, e, h, scale, hyper, out[a:e], post, comb)
        mark("Stroeme")
        return out, x16, ids, weights

    def write(a, e, h, scale, hyper, y, post, comb):
        if hyper is not None and hyper is small:
            return small.write(h[a:e], scale[a:e], y, post, comb)
        f = h[a:e] if scale is None else h[a:e] * scale[a:e, :, None]
        if hyper is not None:
            hyper.write(f, y, post, comb)
        else:
            f = text.spread(y, f, post, comb)
        if scale is not None:
            scale[a:e] = narrow(f, h[a:e])
        elif f.data_ptr() != h[a:e].data_ptr():
            h[a:e] = f

    # -- right: the block over 512 rows, 8 experts, against torch in fp32 over the same unpacked weights
    global WAY
    with torch.inference_mode():
        n, some = 512, range(8)
        full = torch.randn((n, c.hc, c.hidden), device=DEV, generator=g)
        h0 = torch.empty_like(full, dtype=torch.float16)
        s0 = narrow(full, h0)
        full = h0 * s0[..., None]
        pre0, pick, ids = torch.rand((n, c.hc), device=DEV, generator=g), picks(n), torch.stack([torch.randperm(8, device=DEV)[: c.top_k] for _ in range(n)]).int()
        got = {}
        for WAY in WAYS:
            h, s = h0.clone(), s0.clone()
            out, x16, ids_, w = block(h, s, pre0.clone(), state(), pick, ids, some)
            got[WAY] = h * s[..., None]
        shared = text.gated(f"layers.{L}.ffn.shared_experts.", x16.float())
        want = torch.zeros((n, c.hidden), device=DEV)
        for e in some:
            m = {k: torch.empty((int(v["trellis"].shape[0]) * 16, int(v["trellis"].shape[1]) * 16), dtype=torch.float16, device=DEV) for k, v in three[e].items()}
            for k, v in three[e].items():
                ext.reconstruct_had_slice(m[k], v["trellis"], v["suh"], v["svh"], float(v["trellis"].shape[2]) / 16.0, False, True, 0)
            r, j = (ids == e).nonzero(as_tuple=True)
            x = x16[r].float()
            y = (torch.nn.functional.silu((x @ m["w1"].float()).clamp_max(c.limit)) * (x @ m["w3"].float()).clamp(-c.limit, c.limit)) @ m["w2"].float()
            want.index_add_(0, r, y * w[r, j, None])
        check("8 Experten gemeinsam entpackt gegen torch fp32", distance(out - shared, want), 5e-3)
        was = D.FUSED, D.HYPER, text.lin, text.__dict__.pop("route", None)
        i, _w = text.route(L, x16.float())
        if was[3] is not None:
            j = was[3](L, x16)[0]
            check("Router: Anteil anderer Experten durch Zeilen in fp16", float((i.sort(-1).values != j.sort(-1).values).double().mean()), 1e-2)
        D.FUSED = D.HYPER = False
        text.lin = lambda name, x: x.float() @ dense.matrix(name).float()
        try:
            slow = full.clone()
            block(slow, None, pre0.clone(), state(), pick, ids, some)
        finally:
            D.FUSED, D.HYPER, text.lin, route = was
            if route is not None:
                text.route = route
        for WAY in WAYS:
            check(f"ganze Schicht (512 Zeilen), Stroeme {WAY}, gegen torch fp32, was sie an den Stroemen aendert", distance(got[WAY] - full, slow - full), 2e-2)
        del h, slow, out, x16, got, full
        say(f"geprueft nach {time.time() - T0:.0f} s")
        if BAD:
            return say("FALSCH:", "; ".join(BAD), "-- keine Zeiten")

        # -- how fast
        skew = torch.randn((c.experts,), device=DEV, generator=g) * 0.6
        for n in WIDTHS:
            if left() < 6 + n / 4000:
                say("Frist, nicht gemessen:", n)
                continue
            torch.cuda.empty_cache()
            h, scale = torch.empty((n, c.hc, c.hidden), dtype=torch.float16, device=DEV), torch.empty((n, c.hc), device=DEV)
            for a in range(0, n, 2048):
                scale[a: a + 2048] = narrow(torch.randn((min(n, a + 2048) - a, c.hc, c.hidden), device=DEV, generator=g), h[a: a + 2048])
            pre, pick = torch.rand((n, c.hc), device=DEV, generator=g), picks(n)
            ids = (torch.rand((n, c.experts), device=DEV, generator=g).log_().neg_().log_().neg_() + skew).topk(c.top_k, -1).indices.int()
            wide = "RTX 5090" in torch.cuda.get_device_name(0)                                  # (the host's card: its streams stand in fp32 today, its ranges are 4 096 rows)
            for WAY in (*WAYS, *(("fp32",) if wide else ())):
                best, own = None, (h * scale[..., None], None) if WAY == "fp32" else (h, scale)
                RANGE = 4096 if wide else 2048
                for _ in range(2):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    had, clock, t = torch.cuda.memory_allocated(), Clock(), time.perf_counter()
                    block(*own, pre, state(), pick, ids, mark=clock)
                    got, t = clock.read(), time.perf_counter() - t
                    exl3_recon.settle()
                    if best is None or sum(got.values()) < sum(best[0].values()):
                        best = got, t, torch.cuda.max_memory_allocated() - had, f"{RANGE}, Stroeme {WAY}"
                told(n, *best)
                own = None
            del h, scale, pre, pick, ids


main()
say(f"ENDE nach {time.time() - T0:.0f} s" + (": FALSCH" if BAD else ""))
sys.exit(1 if BAD else 0)
