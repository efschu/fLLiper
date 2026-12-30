# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: what the cut of the prefill pipeline hangs on, measured on ONE card in under a minute: the dense part of one block (its experts are a stand-in) at 8k, 16k and 24k rows, and an expert with
many rows.

    pd_dense_times.py ds|nc|ex|v100 [seconds]

``ds`` = DeepSeek-V4.1, ``nc`` = NemoChonk 422B, ``ex`` = DeepSeek's experts packed / unpacked, ``v100`` = experts and DeepSeek's dense part in the V100's own environment (weights of the right shapes, random
values). The checkpoint is /m. Times are the card's (events on the compute stream), the mean of the runs behind the first one; a measurement that fails says why and the next one runs. A line a measurement: ZEIT."""
import json
import os
import struct
import sys
import time

import torch

WHAT, T0, LIMIT = sys.argv[1], time.time(), float(sys.argv[2]) if len(sys.argv) > 2 else 55.0
WIDTHS, BEFORE = (8192, 16384, 24576), (0, 80000)
CKPT = "/m/"
if WHAT == "v100":                                       # (a slim environment: the packages' own __init__ are not run)
    import types

    sys.path.append("/opt/venv/lib/python3.12/site-packages")
    for name in ("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe", "flliper.srt.models"):
        mod = types.ModuleType(name)
        mod.__path__ = [os.path.join("/b/python", *name.split("."))]
        sys.modules[name] = mod
        if "." in name:
            setattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2], mod)
    none = types.ModuleType("flliper.srt.projection")
    none.runtime = lambda: None
    sys.modules["flliper.srt.projection"] = sys.modules["flliper.srt"].projection = none

DEV = torch.device("cuda:0")
KINDS = {"I16": torch.int16, "F16": torch.float16, "F32": torch.float32, "BF16": torch.bfloat16, "U8": torch.uint8, "I64": torch.int64, "I32": torch.int32}
HEADS = {}
with open(CKPT + "model.safetensors.index.json") as fh:
    WHERE = json.load(fh)["weight_map"]


def say(*a):
    print(*a, flush=True)


def left():
    return LIMIT - (time.time() - T0)


def entry(name):
    path = CKPT + WHERE[name]
    if path not in HEADS:
        fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        HEADS[path] = fd, 8 + n, json.loads(os.pread(fd, n, 8))
    fd, at, head = HEADS[path]
    return fd, at, head[name]


def raw(name):
    fd, at, e = entry(name)
    a, b = e["data_offsets"]
    if a == b:
        return torch.empty(e["shape"], dtype=KINDS[e["dtype"]])
    buf, got = bytearray(b - a), 0
    while got < b - a:
        got += os.preadv(fd, [memoryview(buf)[got:]], at + a + got)
    return torch.frombuffer(buf, dtype=KINDS[e["dtype"]]).reshape(e["shape"])


class Marks:
    """Points on the compute stream; what lies between two of them counts for the later one's name."""

    def __init__(self):
        self.points = []

    def __call__(self, name, *_a):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.points.append((name, e))

    def parts(self):
        torch.cuda.synchronize()
        out = {}
        for (_n, a), (name, b) in zip(self.points, self.points[1:]):
            out[name] = out.get(name, 0.0) + a.elapsed_time(b)
        return out


NOW = [None]                                             # the marks of the run under way


def mark(name, *_a):
    if NOW[0] is not None:
        NOW[0](name)


def measure(title, rows, run, times=3):
    try:
        ms, parts, most = [], [], 0
        for i in range(times):
            if i > 1 and left() < 6:
                break
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            had = torch.cuda.memory_allocated()
            NOW[0] = Marks()
            mark("begin")
            run()
            mark("end")
            got = NOW[0].parts()
            NOW[0] = None
            ms.append(sum(got.values()))
            parts.append(got)
            most = max(most, torch.cuda.max_memory_allocated() - had)
        ms, parts = ms[1:] or ms, parts[1:] or parts
        m = sum(ms) / len(ms)
        mean = {k: sum(p.get(k, 0.0) for p in parts) / len(parts) for k in parts[-1]}
        say(f"ZEIT {title} | {rows} Zeilen: {m:.1f} ms = {1e3 * m / rows:.2f} us je Zeile | Speicher {most / 2**20:.0f} MiB | "
            + ", ".join(f"{k} {v:.1f}" for k, v in mean.items() if v > 0.04 * m))
        return m
    except Exception as exc:  # noqa: BLE001 -- the next measurement runs
        NOW[0] = None
        say(f"FEHLER {title} | {rows} Zeilen: {type(exc).__name__}: {str(exc)[:300]}")
        torch.cuda.empty_cache()
        return None


# ---- DeepSeek-V4.1 ------------------------------------------------------------------------------------------------------------------------------
def packed_trunk(cfg):
    """The server's own packed linears with three blocks' real weights."""
    from flliper.srt.models.deepseek_v41_server import _Trunk

    t = _Trunk(cfg, DEV)
    for name in WHERE:
        if name.startswith(("layers.0.", "layers.2.", "layers.3.")) and ".ffn.experts." not in name and ".engram." not in name and name.endswith((".trellis", ".suh", ".svh")):
            t.put(name, raw(name))
    say(f"Gewichte da nach {time.time() - T0:.0f} s, Platz für entpackte {t.scratch() / 2**20:.0f} MiB")
    return t.lin, t.unpacked


def fp16_trunk(_cfg):
    """A V100's: every weight unpacked in fp16."""
    have = {}

    def weight(name):
        if name not in have:
            k, n, _w = entry(name + ".trellis")[2]["shape"]
            have[name] = torch.randn((16 * k, 16 * n), device=DEV).mul_((16 * k) ** -0.5).half()
        return have[name]

    return lambda name, x: x.half() @ weight(name), lambda wide, groups, rows: (weight(wide), torch.stack([weight(g) for g in groups]))


def deepseek(trunk_of):
    from flliper.srt.models import deepseek_v41 as D

    c = D.V41Config.from_dir(CKPT)
    lin, unpacked = trunk_of(c)
    plain, zeros = {}, {}

    def get(name):
        if name not in plain:
            plain[name] = raw(name).float().to(DEV)
        return plain[name]

    def marked(name, x):
        y = lin(name, x)
        mark(name.split(".", 2)[-1].split(".slice")[0])
        return y

    def experts(_l, x, _ids, _w):
        n = int(x.shape[0])
        if zeros.get("n") != n:
            zeros.update(n=n, y=torch.zeros((n, c.hidden), device=DEV))
        return zeros["y"]

    m = D.V41Text(c, marked, get, experts, DEV, None)
    m.unpacked = unpacked
    D.dense_mark = mark
    select, store = m._select, m._store

    def marked_select(*a):
        y = select(*a)
        mark("Indexer")
        return y

    def marked_store(*a):
        store(*a)
        mark("Quelle schreiben")

    m._select, m._store = marked_select, marked_store
    for rows in WIDTHS:
        for before in BEFORE:
            if left() < 8:
                return say("Frist: nicht mehr gemessen ab", rows, "Zeilen,", before, "Token davor")
            st, q = D.V41State.new(c), before // 2
            if before:
                r = torch.cat([D.pack_rows(torch.randn((8192, c.head_dim), device=DEV)) for _ in range(5)])
                st.rows[2] = torch.zeros((131072, int(r.shape[1])), dtype=r.dtype, device=DEV)
                st.rows[2][:q] = r[:q]
                st.keys[2] = torch.zeros((131072, c.index_dim), dtype=D.KEY_DTYPE, device=DEV)
                st.keys[2][:q] = D.quant_e2m1(torch.randn((q, c.index_dim), device=DEV), 32, False).to(D.KEY_DTYPE)
            h, pre, shared = torch.randn((rows, c.hc, c.hidden), device=DEV), torch.full((rows, c.hc), 0.25, device=DEV), {}
            window = torch.randn((135, c.head_dim), device=DEV) if before else None
            for l, name in ((2, "Quelle und Indexer"), (3, "liest"), (0, "nur Fenster")):
                if l == 0 and before:
                    continue

                def run(l=l):
                    st.pos, st.window[l] = before, window
                    with torch.inference_mode():
                        m.block(l, h, pre, st, shared)

                measure(f"DeepSeek dicht, Schicht {l} ({name}), {before} Token davor", rows, run)
            del h, pre, st, window
            shared.clear()
            zeros.clear()
            torch.cuda.empty_cache()


# ---- the 422B -------------------------------------------------------------------------------------------------------------------------------------
def nemochonk():
    """One GDP and one attention block in the model's plain form (the server's attention picks its rows with other kernels: that one is an upper bound)."""
    from flliper.srt.configs.mistral_large_5 import map_checkpoint_name, mistral_large_5_config_from_params, read_params, sublayer_index
    from flliper.srt.models import mistral_large_5 as M
    from flliper.srt.models import ml5_exl3 as X

    c = mistral_large_5_config_from_params(read_params(CKPT))
    c.exl3_dense_bits = {k: v for k, v in X.dense_table(CKPT, c).items() if k.startswith("blocks.")}         # (no head in these models)
    specs = c.blocks
    index = sublayer_index(specs)
    moe = [i for i, b in enumerate(specs) if b.ffn == M.FFN_MOE]
    M.dense_mark = mark
    for name, b in (("GDP", next(i for i in moe if specs[i].mixer == M.MIXER_GDP)), ("Attention", next(i for i in moe if specs[i].mixer != M.MIXER_GDP))):
        with torch.device("meta"):
            m = M.MistralLarge5TextModel(c, torch.bfloat16, first_block=b, last_block=b, with_embed=False, with_head=False)
        M.materialize_gdp_fused(m, DEV)
        for mod in m.modules():
            for k, p in list(mod._parameters.items()):
                if p is not None and p.device.type == "meta":
                    mod._parameters[k] = torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=DEV), requires_grad=False)

        def tensors():
            for k in WHERE:
                if ".experts." in k:
                    continue
                part = X.split_target(k)
                a = map_checkpoint_name(k if part is None else part[0], specs, index)
                if a.target and a.target.startswith(f"blocks.{b}."):
                    yield k, raw(k)

        n = M.load_checkpoint(m, tensors(), strict=False)
        block = m.blocks[str(b)]
        block.moe.routed = lambda latent, _ids, _w: torch.zeros(tuple(latent.shape), dtype=torch.float32, device=DEV)
        say(f"422B: {len(specs)} Blöcke, {len(moe)} mit Experten; Block {b} ({name}): {n['loaded']} Tensoren nach {time.time() - T0:.0f} s, "
            f"{sum(p.numel() * p.element_size() for p in m.parameters()) / 2**20:.0f} MiB")
        for rows in WIDTHS:
            for before in BEFORE:
                if name == "GDP" and before:
                    continue
                if left() < 8:
                    return say("Frist: nicht mehr gemessen ab", name, rows, "Zeilen,", before, "Token davor")
                h = torch.randn((rows, c.num_residual_streams, c.hidden_size), device=DEV).to(torch.bfloat16)
                have = {}
                if before:
                    key = block.mixer.indexer.qkw(h[:2, 0])[1]
                    have = {"KV": torch.randn((before, 2 * c.head_dim), device=DEV).to(torch.bfloat16), "IK": torch.randn((before, int(key.shape[-1])), device=DEV).to(key.dtype)}

                def run():
                    with torch.inference_mode():
                        block(h.clone(), dict(have))

                measure(f"422B dicht, {name}, {before} Token davor", rows, run)
                del h
                torch.cuda.empty_cache()


# ---- experts with many rows -------------------------------------------------------------------------------------------------------------------------
def asks(experts, rows_each, hidden):
    n = experts * rows_each // 6
    ids = torch.stack([torch.randperm(experts, device=DEV)[:6] for _ in range(n)]).int()
    return n, ids, torch.rand((n, 6), device=DEV), torch.randn((n, hidden), device=DEV)


def per_expert(ms, experts, rows):
    if ms:
        say(f"     = {1e3 * ms / experts:.0f} us je Experte, {1e3 * ms / (6 * rows):.2f} us je Zugriff")


def experts_wide():
    from flliper.srt.expfmt import entry
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as G
    from flliper.srt.expfmt.registry import ExpertKind

    kind, n = ExpertKind(clamp=10.0), 12
    entry.current_kind = lambda: kind
    host = A.block_from_projections([tuple(A.projection(*(raw(f"layers.10.ffn.experts.{e}.{w}.{p}") for p in ("trellis", "suh", "svh")), "mul1") for w in ("w1", "w3", "w2")) for e in range(n)])
    block = A.Exl3ArenaBlock(*(getattr(host, f).to(DEV) for f in ("w13", "w2", "su13", "sv13", "su2", "sv2")), codebook="mul1")
    for each in (64, 128, 256, 384, 512):
        rows, ids, w, x = asks(n, each, block.hidden)
        for way in ("", "fp16", "int8"):
            os.environ["FLLIPER_EXL3_PREFILL_UNPACK"], os.environ["FLLIPER_EXL3_PREFILL_UNPACK_MIN_ROWS"] = way, "1"
            per_expert(measure(f"Experte {way or 'gepackt'}, {each} Zeilen je Experte", rows, lambda: G.masked_moe(x.half(), block, ids, w, out_fp32=True), 4), n, rows)


def experts_v100():
    hidden, inter, n = 5120, 2304, 16
    up, down = (torch.randn(s, device=DEV).mul_(s[0] ** -0.5).half() for s in ((hidden, inter), (inter, hidden)))
    for each in (64, 128, 256, 384, 512, 2048):
        x = torch.randn((each, hidden), device=DEV).half()

        def run():
            for _ in range(20):
                (torch.nn.functional.silu(x @ up) * (x @ up)) @ down

        ms = measure("V100 Experte entpackt in fp16 (nur die drei Produkte)", each, run, 4)
        if ms:
            say(f"     = {1e3 * ms / 20:.0f} us je Experte, {1e3 * ms / 20 / each:.2f} us je Zugriff")
    from flliper.srt.layers.moe import formhp_v100_exl3 as V

    lib = V.open_lib(print)
    shape = {w: entry(f"layers.10.ffn.experts.0.{w}.trellis")[2]["shape"] for w in ("w1", "w2")}
    bits = lambda s: torch.randint(-32768, 32767, s, dtype=torch.int16, device=DEV)   # noqa: E731
    ones = lambda s, v: torch.full(s, v, device=DEV).half()   # noqa: E731
    fields = {"w13": bits((n, 2, *shape["w1"])), "w2": bits((n, *shape["w2"])), "su13": ones((n, 2, hidden), 1.0), "sv13": ones((n, 2, inter), 0.01), "su2": ones((n, inter), 1.0),
              "sv2": ones((n, hidden), 0.01)}
    here = torch.cat([torch.arange(n, dtype=torch.int32, device=DEV), torch.tensor([-1], dtype=torch.int32, device=DEV)])
    for each in (3, 16, 64, 128, 256, 512):               # (3 rows: this kernel decodes an expert once for up to 64, what is left is the decoding, an upper bound of unpacking one for good)
        rows, ids, w, x = asks(n, each, hidden)
        work = V.Exl3Work(rows, 6, hidden, inter, DEV, runs_for=n)
        per_expert(measure(f"V100 Experte gepackt (Läufe zu 64), {each} Zeilen je Experte" + (" = fast nur Entschlüsseln" if each == 3 else ""), rows,
                           lambda: V.layer_call_runs(lib, work, fields, here, x.to(torch.bfloat16), ids, w, "mul1", rows=64, clamp=10.0), 4), n, rows)


if __name__ == "__main__":
    free, total = torch.cuda.mem_get_info()
    say(WHAT, torch.cuda.get_device_name(0), f"frei {free / 2**30:.1f} von {total / 2**30:.1f} GiB, torch {torch.__version__}")
    if WHAT == "ds":
        deepseek(packed_trunk)
    elif WHAT == "nc":
        nemochonk()
    elif WHAT == "ex":
        experts_wide()
    elif WHAT == "v100" and len(sys.argv) > 3:
        experts_v100()                                   # (the experts alone)
    else:
        try:
            experts_v100()
        except Exception as exc:  # noqa: BLE001 -- the dense part is measured whatever became of the experts
            say(f"FEHLER V100 Experten: {type(exc).__name__}: {str(exc)[:300]}")
        deepseek(fp16_trunk)
    say(f"Ende nach {time.time() - T0:.0f} s")
