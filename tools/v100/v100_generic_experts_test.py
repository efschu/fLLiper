#!/usr/bin/env python3
"""formhp-v100-generic-1106: the V100 experts library over formhp_v100_forms -- fast form bit-identical to the v1 library, grouped
form on the real checkpoint and on a synthetic NON-Qwen3.8 geometry, each against an fp32 reference from the checkpoint bits.

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-generic-1106/tools/v100/v100_generic_experts_test.py --device 1 \
      --v1 /tmp/formhp_v100_experts_c41182e1f.py'

  A  fast form (make_experts on the NVFP4 checkpoint) == the v1 module (git show c41182e1f:...formhp_v100_experts.py) bit for bit:
     decode M1 / M6 / M16 and prefill 300 / 4096, layers 0 / 47; the ON line V100-KERNEL form=fast is logged.
  B  grouped form forced (FLLIPER_FORMHP_V100_FORM=grouped) on the same checkpoint: error vs fp32 within the bf16 class (ratio < 1),
     decode graph == eager, ON line form=grouped.
  C  synthetic ModelOpt NVFP4 checkpoint hidden 2048 / inter 768 / 128 experts / top 8 / 2 layers (random codes, e4m3 scales incl.
     subnormal codes and the sign bit, fp32 globals gate != up): make_experts picks grouped by itself; partial vs fp32 reference
     (decode, prefill), negative control ran at load; a NaN scale code is refused by name.
Exit 1 on any failure; prints RESULT_JSON.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe")
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def deq(t, dev, lut):
    w = t["weight"].to(dev)
    n = w.shape[0]
    codes = torch.stack([w & 15, w >> 4], dim=-1).view(n, -1).long()
    return lut[codes] * t["weight_scale"].to(dev).float().repeat_interleave(16, 1) * t["weight_scale_2"].to(dev).float().reshape(())


def ref_partial(raw, x32, ids, w, dev, H, I, bf16=False):
    lut = torch.tensor(E2M1, dtype=torch.float32, device=dev)
    rnd = (lambda z: z.bfloat16().float()) if bf16 else (lambda z: z)
    T, K = ids.shape
    out = torch.zeros(T, H, dtype=torch.float32, device=dev)
    xx = rnd(x32)
    flat = ids.reshape(-1)
    tok = torch.arange(T, device=dev).repeat_interleave(K)
    wf = w.reshape(-1).float()
    for e in sorted(set(flat.tolist()) & set(raw)):
        sel = torch.nonzero(flat == e).squeeze(1)
        t = tok[sel]
        r = raw[e]
        w13 = torch.cat([deq(r["gate_proj"], dev, lut), deq(r["up_proj"], dev, lut)], 0)
        w2 = deq(r["down_proj"], dev, lut)
        gu = rnd(xx[t] @ w13.t())
        a = rnd(F.silu(gu[:, :I]) * gu[:, I:])
        out.index_add_(0, t, rnd(a @ w2.t()) * wf[sel, None])
    return rnd(out)


def rel(y, ref):
    n = ref.norm(dim=1)
    ok = n > 0
    r = (y.float() - ref).norm(dim=1)[ok] / n[ok]
    return float(r.max()) if r.numel() else 0.0, float(r.mean()) if r.numel() else 0.0


def ids_for(T, own, E, K, gen, dev, lo=2, hi=4):
    others = torch.tensor(sorted(set(range(E)) - set(own)))
    ownt = torch.tensor(own)
    ids = torch.empty(T, K, dtype=torch.int64)
    for t in range(T):
        h = min(len(own), int(torch.randint(lo, hi + 1, (1,), generator=gen)))
        a = ownt[torch.randperm(len(ownt), generator=gen)[:h]]
        b = others[torch.randperm(len(others), generator=gen)[:K - h]]
        ids[t] = torch.cat([a, b])[torch.randperm(K, generator=gen)]
    return ids.to(dev), torch.softmax(torch.randn(T, K, generator=gen) * 1.5, 1).float().to(dev)


def graph_eq(lib, L, T, H, K, gen, dev):
    wk = lib.work_for(T)
    h = torch.randn(T, H, generator=gen).bfloat16().to(dev)
    ids, w = ids_for(T, lib.holds(L), lib_E(lib), K, gen, dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            lib.decode_into(wk, L, h, ids, w)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lib.decode_into(wk, L, h, ids, w)
    wk.out.zero_()
    g.replay()
    torch.cuda.synchronize()
    yg = wk.out.clone()
    ye = lib.partial(L, h, ids, w)
    return bool(torch.equal(yg, ye))


def lib_E(lib):
    return int(getattr(lib, "E", 512) if not isinstance(getattr(lib, "E", None), type(None)) else 512)


def phase_a(m, v1, dev, gen, res):
    assign = {0: sorted(torch.randperm(512, generator=gen)[:40].tolist()), 47: sorted(torch.randperm(512, generator=gen)[:40].tolist())}
    LOG.clear()
    new = m.make_experts(CKPT, assign, dev, log=log, negative_control=True)
    on = [s for s in LOG if s.startswith("V100-KERNEL") and "form=fast" in s]
    old = v1.V100Experts(CKPT, assign, dev, log=None, negative_control=False)
    ok = type(new).__name__ == "V100Experts" and bool(on)
    same = {}
    for L in assign:
        for T in (1, 6, 16, 300, 4096):
            ids, w = ids_for(T, assign[L], 512, 10, gen, dev) if T <= 16 else (
                torch.topk(torch.randn(T, 512, generator=gen), 10, 1).indices.to(dev),
                torch.softmax(torch.randn(T, 10, generator=gen), 1).float().to(dev))
            h = torch.randn(T, 2560, generator=gen).bfloat16().to(dev)
            same[f"L{L}_T{T}"] = bool(torch.equal(new.partial(L, h, ids, w), old.partial(L, h, ids, w)))
    ok = ok and all(same.values())
    res["A"] = dict(ok=ok, cls=type(new).__name__, on_line=on[:1], bitequal=same)
    log(f"[A] fast form == v1 bit for bit: {same}; ON {on[:1]} -> {'PASS' if ok else 'FAIL'}")
    del new, old
    torch.cuda.empty_cache()
    return ok


def phase_b(m, dev, gen, res):
    os.environ["FLLIPER_FORMHP_V100_FORM"] = "grouped"
    try:
        assign = {0: sorted(torch.randperm(512, generator=gen)[:30].tolist()), 47: sorted(torch.randperm(512, generator=gen)[:30].tolist())}
        LOG.clear()
        lib = m.make_experts(CKPT, assign, dev, log=log)
    finally:
        os.environ.pop("FLLIPER_FORMHP_V100_FORM", None)
    on = [s for s in LOG if s.startswith("V100-KERNEL") and "form=grouped" in s]
    acc, ok = {}, type(lib).__name__ == "V100ExpertsGrouped" and bool(on)
    for L in assign:
        raw = m.load_layer_raw(CKPT, L, assign[L])
        for T in (1, 6, 300):
            ids, w = ids_for(T, assign[L], 512, 10, gen, dev)
            x32 = torch.randn(T, 2560, generator=gen).bfloat16().float().to(dev)
            y = lib.partial(L, x32.bfloat16(), ids, w)
            r32 = ref_partial(raw, x32, ids, w, dev, 2560, 640)
            rb = ref_partial(raw, x32, ids, w, dev, 2560, 640, bf16=True)
            e, eb = rel(y, r32), rel(rb, r32)
            acc[f"L{L}_T{T}"] = dict(mean=e[1], max=e[0], bf16_mean=eb[1], ratio=e[1] / max(eb[1], 1e-30), nan=bool(~torch.isfinite(y).all()))
            ok = ok and acc[f"L{L}_T{T}"]["ratio"] < 1.0 and not acc[f"L{L}_T{T}"]["nan"]
    geq = {T: graph_eq(lib, 47, T, 2560, 10, gen, dev) for T in (1, 6)}
    ok = ok and all(geq.values())
    res["B"] = dict(ok=ok, acc=acc, graph_eq_eager=geq, on_line=on[:1])
    log(f"[B] grouped on the Qwen3.8 checkpoint: {json.dumps(acc)} graph==eager {geq} -> {'PASS' if ok else 'FAIL'}")
    del lib
    torch.cuda.empty_cache()
    return ok


def write_synthetic(d, H, I, E, K, Ls, held, gen, tie_gate_up=False, special_codes=True):
    from safetensors.torch import save_file

    os.makedirs(d, exist_ok=True)
    cfg = {"architectures": ["SynthMoe"], "hidden_size": H, "moe_intermediate_size": I, "num_experts": E,
           "num_experts_per_tok": K, "num_hidden_layers": Ls,
           "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    json.dump({"quantization": {"quant_algo": "NVFP4"}}, open(os.path.join(d, "hf_quant_config.json"), "w"))
    wm, tens = {}, {}
    for L in range(Ls):
        for e in held[L]:
            for p, (r, c) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                pre = f"model.layers.{L}.mlp.experts.{e}.{p}."
                tens[pre + "weight"] = torch.randint(0, 256, (r, c // 2), dtype=torch.uint8, generator=gen)
                sc = torch.randint(0x28, 0x50, (r, c // 16), dtype=torch.uint8, generator=gen)
                if special_codes:  # subnormal codes and the sign bit (the grouped form carries them; Marlin's scale bytes do not)
                    sc[0, :4] = torch.tensor([0x01, 0x05, 0x81, 0xB0], dtype=torch.uint8)
                tens[pre + "weight_scale"] = sc.view(torch.float8_e4m3fn)
                gl = float(torch.rand(1, generator=gen)) * 0.004 + 0.0005
                if tie_gate_up and p == "up_proj":  # ModelOpt exports ONE global for gate and up (a Marlin w13 carries one)
                    gl = float(tens[f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight_scale_2"])
                tens[pre + "weight_scale_2"] = torch.tensor(gl, dtype=torch.float32)
    save_file(tens, os.path.join(d, "model-00001.safetensors"))
    wm = {k: "model-00001.safetensors" for k in tens}
    json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))


def phase_c(m, dev, gen, res, tmp):
    H, I, E, K, Ls = 2048, 768, 128, 8, 2
    held = {L: sorted(torch.randperm(E, generator=gen)[:24].tolist()) for L in range(Ls)}
    d = os.path.join(tmp, "synth")
    write_synthetic(d, H, I, E, K, Ls, held, gen)
    F_ = m.load_forms()
    sel = F_.select_for_checkpoint(d)
    LOG.clear()
    lib = m.make_experts(d, held, dev, log=log)
    on = [s for s in LOG if s.startswith("V100-KERNEL")]
    ok = sel.form == "grouped" and sel.max_experts_per_layer == E and type(lib).__name__ == "V100ExpertsGrouped" and bool(on)
    acc = {}
    for L in range(Ls):
        raw = m.load_layer_raw(d, L, held[L])
        for T in (1, 5, 333):
            ids, w = ids_for(T, held[L], E, K, gen, dev)
            x32 = torch.randn(T, H, generator=gen).bfloat16().float().to(dev)
            y = lib.partial(L, x32.bfloat16(), ids, w)
            r32 = ref_partial(raw, x32, ids, w, dev, H, I)
            rb = ref_partial(raw, x32, ids, w, dev, H, I, bf16=True)
            e, eb = rel(y, r32), rel(rb, r32)
            acc[f"L{L}_T{T}"] = dict(mean=e[1], max=e[0], bf16_mean=eb[1], ratio=e[1] / max(eb[1], 1e-30))
            ok = ok and acc[f"L{L}_T{T}"]["ratio"] < 1.0 and bool(torch.isfinite(y).all())
    geq = graph_eq(lib, 1, 6, H, K, gen, dev)
    ok = ok and geq
    del lib
    torch.cuda.empty_cache()
    # NaN scale code -> named refusal
    from safetensors.torch import load_file, save_file
    fn = os.path.join(d, "model-00001.safetensors")
    t = load_file(fn)
    k = f"model.layers.0.mlp.experts.{held[0][0]}.down_proj.weight_scale"
    b = t[k].view(torch.uint8).clone()
    b[3, 2] = 0x7F
    t[k] = b.view(torch.float8_e4m3fn)
    save_file(t, fn)
    try:
        m.make_experts(d, {0: held[0]}, dev, log=None, negative_control=False)
        refused = ""
    except Exception as ex:  # noqa: BLE001
        refused = f"{type(ex).__name__}: {ex}"
    ok = ok and "NaN" in refused and str(held[0][0]) in refused
    res["C"] = dict(ok=ok, selection=sel.on_line(), acc=acc, graph_eq_eager=geq, nan_refusal=refused[:200], on_line=on[:1])
    log(f"[C] synthetic H{H} I{I} E{E} top{K}: {sel.on_line()} acc {json.dumps(acc)} graph==eager {geq}; NaN code -> {refused[:160]} "
        f"-> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--v1", default="", help="the v1 formhp_v100_experts.py (git show c41182e1f:...) for phase A")
    ap.add_argument("--phases", default="ABC")
    a = ap.parse_args()
    dev = torch.device("cuda", a.device)
    torch.cuda.set_device(dev)
    m = load(os.path.join(MOE, "formhp_v100_experts.py"), "formhp_v100_experts")
    assert not any(k.startswith("flliper") for k in sys.modules), "the library pulled in flliper"
    gen = torch.Generator().manual_seed(1106)
    res, ok = {}, True
    tmp = tempfile.mkdtemp(prefix="v100gen-", dir="/dev/shm")
    try:
        if "A" in a.phases:
            ok &= phase_a(m, load(a.v1, "formhp_v100_experts_v1"), dev, gen, res)
        if "B" in a.phases:
            ok &= phase_b(m, dev, gen, res)
        if "C" in a.phases:
            ok &= phase_c(m, dev, gen, res, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("RESULT_JSON " + json.dumps(res, default=str))
    log("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
