#!/usr/bin/env python3
"""formhp-v100-generic-1106: swaps (formhp_arena_1cat) on the GROUPED form -- the Qwen3.8 checkpoint (form forced) and a synthetic
NVFP4 checkpoint of another geometry (hidden 2048 / inter 768 / 128 experts / top 8).

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-generic-1106/tools/v100/v100_generic_ingest_test.py --device 1'

Per case:
  1. warm + selftest (export -> Marlin payload -> LAND under a free id -> export: bytes identical);
  2. release x, LAND y from the checkpoint, COMMIT: partial() bit-equal to a fresh arena holding y (decode T1/6, prefill 300);
  3. export_native == the safetensors bytes of y; export_marlin payload == checkpoint_to_marlin (nvfp4_expert_layouts reference);
  4. release y, LAND it from its Marlin payload, COMMIT: bit-equal again;
  5. a NaN scale code in the payload is refused by name and the slot stays free.
Exit 1 on any failure.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe")
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"


def log(*a):
    print(*a, flush=True)


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def same_raw(a, b):
    for p in ("gate_proj", "up_proj", "down_proj"):
        for s in ("weight", "weight_scale", "weight_scale_2"):
            x, y = a[p][s].cpu().reshape(-1), b[p][s].cpu().reshape(-1)
            if x.dtype != y.dtype or not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                return False
    return True


def ids_with(T, held, y, E, K, gen, dev):
    others = sorted(set(range(E)) - set(held) - {y})
    ids = torch.empty(T, K, dtype=torch.int64)
    for t in range(T):
        a = [y] + [held[int(i)] for i in torch.randperm(len(held), generator=gen)[:2]]
        b = [others[int(i)] for i in torch.randperm(len(others), generator=gen)[:K - 3]]
        ids[t] = torch.tensor(a + b)[torch.randperm(K, generator=gen)]
    return ids.to(dev), torch.softmax(torch.randn(T, K, generator=gen), 1).float().to(dev)


def case(X, G, ckpt, L, dev, gen, tag):
    F = X.load_forms()
    sel = F.select(F.format_from_checkpoint(ckpt)[0], F.geometry_from_checkpoint(ckpt), env={F.FORM_ENV: "grouped"})
    g = sel.geometry
    E, K = g.n_experts, g.top_k
    perm = torch.randperm(E, generator=gen).tolist()
    S, x, y = sorted(perm[:12]), perm[12], perm[13]
    kw = dict(selection=sel, log=None, negative_control=False)
    A = X.make_experts(ckpt, {L: S + [x]}, dev, spare=1, **kw)
    ing = G.V100Ingest(A, log=log)
    ing.warm()
    st = ing.selftest()
    res = {"selftest": st}
    ing.release(L, x)
    ing.ingest_checkpoint(L, y, publish=True)
    B = X.make_experts(ckpt, {L: S + [y]}, dev, **kw)
    eq = {}
    for T in (1, 6, 300):
        ids, w = ids_with(T, S, y, E, K, gen, dev)
        h = torch.randn(T, g.hidden, generator=gen).bfloat16().to(dev)
        eq[f"T{T}"] = bool(torch.equal(A.partial(L, h, ids, w), B.partial(L, h, ids, w)))
    res["land_ckpt_bitequal"] = eq
    raw_y = X.load_layer_raw(ckpt, L, [y])[y]
    res["export_native_eq_ckpt"] = same_raw(ing.export_native(L, y), raw_y)
    fields, exact = ing.export_marlin(L, y)
    rf, re_ = G.checkpoint_to_marlin(raw_y)
    pay = G.marlin_to_payload(fields, exact, H=g.hidden, I=g.inter)
    ref = G.marlin_to_payload({k: v.to(dev) for k, v in rf.items()}, re_.to(dev), H=g.hidden, I=g.inter)
    res["export_marlin_eq_reference"] = bool(torch.equal(pay, ref))
    ing.release(L, y)
    ing.ingest_marlin_payload(L, y, pay.clone(), publish=True)
    eq2 = {}
    for T in (1, 6, 300):
        ids, w = ids_with(T, S, y, E, K, gen, dev)
        h = torch.randn(T, g.hidden, generator=gen).bfloat16().to(dev)
        eq2[f"T{T}"] = bool(torch.equal(A.partial(L, h, ids, w), B.partial(L, h, ids, w)))
    res["land_marlin_bitequal"] = eq2
    # NaN scale code -> refused by name, slot stays free
    ing.release(L, y)
    bad = dict((p, dict(t)) for p, t in raw_y.items())
    sc = bad["up_proj"]["weight_scale"].view(torch.uint8).clone()
    sc[1, 1] = 0x7F
    bad["up_proj"]["weight_scale"] = sc.view(torch.float8_e4m3fn)
    free0 = len(ing.free_slots(L))
    try:
        ing.ingest_native(L, y, bad)
        refused = ""
    except G.V100IngestError as ex:
        refused = str(ex)
    res["nan_refused"] = refused[:200]
    res["slot_stays_free"] = len(ing.free_slots(L)) == free0
    ok = (all(eq.values()) and all(eq2.values()) and res["export_native_eq_ckpt"] and res["export_marlin_eq_reference"]
          and "NaN" in refused and res["slot_stays_free"])
    log(f"[{tag}] {sel.on_line()}: {json.dumps(res, default=str)} -> {'PASS' if ok else 'FAIL'}")
    del A, B, ing
    torch.cuda.empty_cache()
    return ok, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda", a.device)
    torch.cuda.set_device(dev)
    X = load("formhp_v100_experts", "formhp_v100_experts.py")
    G = load("formhp_arena_1cat", "formhp_arena_1cat.py")
    sys.path.insert(0, HERE)
    T = load("v100_generic_experts_test", os.path.join("..", "..", "..", "..", "..", "tools", "v100", "v100_generic_experts_test.py"))
    gen = torch.Generator().manual_seed(611)
    ok, out = True, {}
    tmp = tempfile.mkdtemp(prefix="v100geningest-", dir="/dev/shm")
    try:
        o, out["qwen38_grouped"] = case(X, G, CKPT, 47, dev, gen, "qwen38-grouped")
        ok &= o
        d = os.path.join(tmp, "synth")
        held = {0: list(range(128)), 1: []}
        T.write_synthetic(d, 2048, 768, 128, 8, 2, held, gen, tie_gate_up=True, special_codes=False)  # the swap payload is Marlin:
        # its e4m3 scale bytes carry positive normal codes only (a subnormal / signed code does not survive the host's arena)
        o, out["synthetic"] = case(X, G, d, 0, dev, gen, "synthetic-H2048")
        ok &= o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("RESULT_JSON " + json.dumps(out, default=str))
    log("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
