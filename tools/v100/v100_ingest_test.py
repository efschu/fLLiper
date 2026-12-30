#!/usr/bin/env python3
"""S7 groundwork test: python/flliper/srt/layers/moe/formhp_arena_1cat.py on a Tesla V100 (one card, short run).

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-1106/tools/v100/v100_ingest_test.py --device 1 --bus 0x14'

Arena A: layer 0 = S0 + filler x (a non-last layer: no room beyond its experts), layer 47 = S47 (the last layer: tail pad room).
  1. release x, ingest y0 into the freed slot (checkpoint source); ingest y47 into a tail-pad slot of layer 47.
     LANDED but not published: partial() with y in the ids == partial() with y replaced by a foreign id (y contributes 0).
  2. publish; arena B = fresh load with y0 / y47 from the start: partial() bit-equal to B (decode T 1/4/6/16, prefill 40/300).
  3. export_native == the safetensors bytes; marlin_to_checkpoint == nvfp4_expert_layouts.marlin_to_native reference.
  4. release y0, ingest it again from its MARLIN payload (the swap's transfer format), publish: bit-equal to B again.
  5. refusals: a payload without a finite exact global, an e4m3 code with exponent 0 (slot stays free), a full layer.
  6. time per ingest (wall, incl. the check's host sync): native tensors already on the card / Marlin payload on the card /
     from the checkpoint (safetensors read on the CPU).
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe")
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
H, E, K = 2560, 512, 10


def log(*a):
    print(*a, flush=True)


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ids_with(T, held, extra, gen, dev):
    """T tokens x 10 distinct ids: 2-4 of ``held`` + ``extra`` (always) + foreign ones."""
    others = [e for e in range(E) if e not in set(held) | set(extra)]
    rows = []
    for _ in range(T):
        h = int(torch.randint(2, 5, (1,), generator=gen))
        a = [held[i] for i in torch.randperm(len(held), generator=gen)[:h].tolist()]
        b = [others[i] for i in torch.randperm(len(others), generator=gen)[:K - h - len(extra)].tolist()]
        r = a + list(extra) + b
        rows.append([r[i] for i in torch.randperm(K, generator=gen).tolist()])
    w = torch.softmax(torch.randn(T, K, generator=gen) * 1.5, 1).float()
    return torch.tensor(rows, dtype=torch.int64, device=dev), w.to(dev)


def same_raw(a, b):
    for p in ("gate_proj", "up_proj", "down_proj"):
        for s in ("weight", "weight_scale", "weight_scale_2"):
            x, y = a[p][s].detach().cpu(), b[p][s].detach().cpu()
            if x.dtype != y.dtype or tuple(x.reshape(-1).shape) != tuple(y.reshape(-1).shape):
                return False, f"{p}.{s} {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
            if not torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)):
                return False, f"{p}.{s} bytes differ"
    return True, "bit-equal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--bus", type=lambda s: int(s, 0), default=0x14, help="PCI bus the device must sit on (refuse otherwise)")
    ap.add_argument("--n", type=int, default=8, help="experts per layer in the arena")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1106)
    args = ap.parse_args()
    dev = torch.device("cuda", args.device)
    pb = torch.cuda.get_device_properties(dev).pci_bus_id
    if int(pb) != args.bus:
        raise SystemExit(f"cuda:{args.device} is on bus {pb:#x}, not {args.bus:#x} -- refusing (pass the card you were given)")
    torch.cuda.set_device(dev)
    X = load("formhp_v100_experts", "formhp_v100_experts.py")
    G = load("formhp_arena_1cat", "formhp_arena_1cat.py")
    gen = torch.Generator().manual_seed(args.seed)
    res = {"device": f"cuda:{args.device} bus {pb:#x} {torch.cuda.get_device_name(dev)}", "checks": {}}
    ok_all = True

    def check(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        res["checks"][name] = {"ok": bool(ok), "detail": str(detail)}
        log(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    perm = torch.randperm(E, generator=gen).tolist()
    S0, x0, y0 = perm[:args.n], perm[args.n], perm[args.n + 1]
    S47, y47 = perm[args.n + 2:2 * args.n + 2], perm[2 * args.n + 2]
    q = dict(prefill_slab_tokens=256, log=lambda s: None)
    t0 = time.time()
    A = X.V100Experts(CKPT, {0: S0 + [x0], 47: S47}, dev, **q)
    log(f"arena A loaded {time.time() - t0:.1f}s; layer 0 = {S0}+filler {x0}, layer 47 = {S47}; y0 {y0} y47 {y47}")
    ing = G.V100Ingest(A, log=log)
    check("capacity", ing.capacity(0) == args.n + 1 and ing.capacity(47) == 128,
          f"layer 0 {ing.capacity(0)} (= loaded), layer 47 {ing.capacity(47)} (tail pad)")
    check("nothing flliper in sys.modules", not any(k.startswith("flliper") for k in sys.modules))

    # 1. release x0, land y0 / y47 (checkpoint source), not published yet
    lx = ing.release(0, x0)
    l0 = ing.ingest_checkpoint(0, y0)
    l47 = ing.ingest_checkpoint(47, y47)
    check("slots", l0 == lx and l47 == args.n, f"y0 -> freed slot {l0} (x0 was {lx}), y47 -> pad slot {l47}")
    zfor = {0: [e for e in range(E) if e not in S0 + [y0, x0]][0], 47: [e for e in range(E) if e not in S47 + [y47]][0]}
    for L, y, held in ((0, y0, S0), (47, y47, S47)):
        for T in (1, 6, 40):
            ids, w = ids_with(T, held, [y], gen, dev)
            h = torch.randn(T, H, generator=gen).bfloat16().to(dev)
            idz = torch.where(ids == y, torch.full_like(ids, zfor[L]), ids)
            a, b = A.partial(L, h, ids, w), A.partial(L, h, idz, w)
            check(f"landed-unpublished L{L} T{T}", torch.equal(a, b), "y routed nowhere until the COMMIT (bit-equal to y foreign)")

    # 2. publish, compare with a fresh arena B that has y from the start
    ing.publish(0, y0)
    ing.publish(47, y47)
    t0 = time.time()
    B = X.V100Experts(CKPT, {0: S0 + [y0], 47: S47 + [y47]}, dev, **q)
    log(f"arena B loaded {time.time() - t0:.1f}s")

    def compare(tag):
        for L, y, held in ((0, y0, S0), (47, y47, S47)):
            for T in (1, 4, 6, 16, 40, 300):
                ids, w = ids_with(T, held, [y], gen, dev)
                h = torch.randn(T, H, generator=gen).bfloat16().to(dev)
                a, b = A.partial(L, h, ids, w), B.partial(L, h, ids, w)
                nz = bool(a.abs().sum() > 0)
                check(f"{tag} L{L} T{T}", torch.equal(a, b) and nz, f"bit-equal to fresh arena B, nonzero={nz}")

    compare("ingest(checkpoint)")
    check("holds / experts list", sorted(ing.holds(0)) == sorted(S0 + [y0]) and A.experts[0][l0] == y0,
          f"A.experts[0] = {A.experts[0]}")

    # 3. export and the Marlin conversion against the references
    raw_y0 = X.load_layer_raw(CKPT, 0, [y0])[y0]
    exp = ing.export_native(0, y0)
    ok, why = same_raw(exp, raw_y0)
    check("export_native == safetensors bytes", ok, why)
    raw_dev = {p: {s: t.to(dev) for s, t in d.items()} for p, d in raw_y0.items()}
    fields, exact = G.checkpoint_to_marlin(raw_dev, where="y0")
    payload = G.marlin_to_payload(fields, exact)
    back = ing.marlin_to_checkpoint(*G.marlin_payload_views(payload), where="y0")
    ok, why = same_raw(back, raw_y0)
    check("marlin_to_checkpoint(checkpoint_to_marlin(raw)) == raw", ok, why)
    nl = G.load_layouts_lib()
    mb = nl.MarlinExpertBlock(fields["w13"], fields["w2"], fields["s13"], fields["s2"], fields["gs13"], fields["gs2"],
                              exact[0:1].clone(), exact[1:2].clone())
    nb = nl.marlin_to_native(mb, impl="gather")
    s13 = nl.swap_gate_up(nl.unswizzle_blockscale_batched(nb.s13, 1280, 160), 1)[0]
    w13 = nl.swap_gate_up(nb.w13, 1)[0]
    s2 = nl.unswizzle_blockscale_batched(nb.s2, 2560, 40)[0]
    ref = {"gate_proj": {"weight": w13[:640], "weight_scale": s13[:640], "weight_scale_2": nb.gs13[0]},
           "up_proj": {"weight": w13[640:], "weight_scale": s13[640:], "weight_scale_2": nb.gs13[0]},
           "down_proj": {"weight": nb.w2[0], "weight_scale": s2, "weight_scale_2": nb.gs2[0]}}
    ok, why = same_raw(back, ref)
    check("marlin_to_checkpoint == nvfp4_expert_layouts.marlin_to_native (+ projections)", ok, why)
    ef, ee = ing.export_marlin(0, y0)
    check("export_marlin == checkpoint_to_marlin(raw)", all(torch.equal(ef[f].view(torch.uint8), fields[f].view(torch.uint8))
                                                            for f in G.MARLIN_FIELDS) and torch.equal(ee, exact), "fields + exact")

    # 4. release y0, land it again from its Marlin payload (the swap's transfer format)
    ing.release(0, y0)
    ing.ingest_marlin_payload(0, y0, payload, publish=True)
    compare("ingest(marlin payload)")

    # 5. refusals
    bad = payload.clone()
    G.marlin_payload_views(bad)[1].fill_(float("nan"))
    lyr = 47
    # 3bcdee199 (boot 230v5e): a payload without the exact fp32 pair lands the expert from the CHECKPOINT (exact by definition)
    # instead of a refusal -- the stored bytes must be the safetensors bytes of that expert
    e_nan = perm[-1]
    try:
        ing.ingest_marlin_payload(lyr, e_nan, bad)
        got = ing.export_native(lyr, e_nan)
        want = X.load_layer_raw(CKPT, lyr, [e_nan])[e_nan]
        check("payload without exact global -> landed from the checkpoint", *same_raw(got, want))
        ing.release(lyr, e_nan)
    except G.V100IngestError as e:
        check("payload without exact global -> landed from the checkpoint", False, str(e)[:120])
    braw = {p: dict(d) for p, d in raw_dev.items()}
    ws = braw["down_proj"]["weight_scale"].view(torch.uint8).clone()
    ws.view(-1)[123] = 0x03  # exponent 0 (subnormal)
    braw["down_proj"]["weight_scale"] = ws.view(torch.float8_e4m3fn)
    nfree = len(ing.free_slots(lyr))
    try:
        ing.ingest_native(lyr, perm[-2], braw)
        check("refuse e4m3 exponent-0 code", False, "landed")
    except G.V100IngestError as e:
        check("refuse e4m3 exponent-0 code", "exponent 0" in str(e) and len(ing.free_slots(lyr)) == nfree, str(e)[:140])
    try:
        ing.ingest_native(0, perm[-3], raw_dev)
        check("refuse a full layer", False, "landed")
    except G.V100IngestError as e:
        check("refuse a full layer", "no free local slot" in str(e), str(e)[:100])
    compare("after refusals")

    # 6. time per ingest
    rec = G.native_to_record(raw_dev)
    tm = {}
    for name, fn in (("native_on_card", lambda: ing.ingest_record(0, y0, rec)),
                     ("marlin_payload_on_card", lambda: ing.ingest_marlin_payload(0, y0, payload)),
                     ("checkpoint_cpu_read", lambda: ing.ingest_checkpoint(0, y0))):
        ms = []
        for i in range(args.reps + 2):
            ing.release(0, y0)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            fn()
            ms.append((time.perf_counter() - t0) * 1e3)
            if i == args.reps + 1:
                ing.publish(0, y0)
        ms = ms[2:]
        tm[name] = {"median_ms": round(statistics.median(ms), 3), "min_ms": round(min(ms), 3), "max_ms": round(max(ms), 3)}
        log(f"[time] ingest {name}: median {tm[name]['median_ms']} ms (min {tm[name]['min_ms']}, max {tm[name]['max_ms']}, "
            f"n={len(ms)})")
    t0 = time.perf_counter()
    for _ in range(args.reps):
        ing.export_native(0, y0)
    torch.cuda.synchronize(dev)
    tm["export_native"] = {"median_ms": round((time.perf_counter() - t0) * 1e3 / args.reps, 3)}
    t0 = time.perf_counter()
    for _ in range(args.reps):
        ing.release(0, y0)
        ing.ingest_record(0, y0, rec, publish=True)
    torch.cuda.synchronize(dev)
    tm["release+ingest+publish_native"] = {"mean_ms": round((time.perf_counter() - t0) * 1e3 / args.reps, 3)}
    log(f"[time] export_native {tm['export_native']}, release+ingest+publish {tm['release+ingest+publish_native']}")
    compare("after timing cycles")
    res["time"] = tm

    # 7. selftest of a FULL arena (spare 0, no free local slot anywhere): the in-place round trip, the expert served as before
    del A, B
    torch.cuda.empty_cache()
    full = perm[:128]
    C = X.V100Experts(CKPT, {47: full}, dev, **q)
    ids, w = ids_with(6, full, [], gen, dev)
    h = torch.randn(6, H, generator=gen).bfloat16().to(dev)
    before = C.partial(47, h, ids, w).clone()
    ingC = G.V100Ingest(C, log=log)
    rep = ingC.selftest()
    after = C.partial(47, h, ids, w)
    check("selftest in place (full arena)", rep.get("in_place") is True and torch.equal(before, after) and not ingC.free_slots(47),
          f"{rep}, partial bit-equal before/after")
    res["mem"] = {"allocated_mib": torch.cuda.memory_allocated(dev) >> 20, "free_mib": torch.cuda.mem_get_info(dev)[0] >> 20}
    res["ok"] = ok_all
    n_ok = sum(1 for c in res["checks"].values() if c["ok"])
    log(f"RESULT {'PASS' if ok_all else 'FAIL'}: {n_ok}/{len(res['checks'])} checks")
    print("JSON " + json.dumps(res))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
