#!/usr/bin/env python3
"""formhp-v100-formats-1107: GPU test of the V100 expert path of one checkpoint format (gguf | int4 | fp8 | mxfp4).

ONE run = ONE format, <= ~4 min for 2 layers x 24 experts, exits clean (all VRAM freed by process exit; CUDA graphs and arenas are deleted
first), prints ONE result line (grep '^RESULT') plus compact stage lines. Needs a V100 that nobody else uses: it REFUSES to start (rc 3) while a
process of host:/run/v100-peers.pid is alive.

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-formats-1107/tools/v100/v100_formats_gpu_test.py \
      --format gguf --ckpt /models/Qwen3.8-Flash-Next-GGUF-unsloth/UD-IQ4_XS --device 0 --layers 0,23 --experts 24'
  (--ckpt of a GGUF may be the directory of the shards or one .gguf file; int4: the checkpoint directory)

Stages (each in its own try block: one failing stage does not hide the others):
  load   experts load, the ops admit every type / block config of the checkpoint on THIS card (V100-KERNEL line)
  ref    partial() for T = 1, 6, 64, 300 vs the fp32 reference of the same experts (max_abs and rel error); tolerance --tol
  graph  decode_into captured in a CUDA graph for EVERY decode bucket (--buckets, default 1,2,4,6,8,16,32,48,64) on the first layer and at T = 6 on
         the others (--empty-layer: the last layer starts without an expert) and replayed vs eager: TOLERANCE rel <= --tol-graph (default 5e-3); the two runs may differ
         in the last fp16 bits (the wna16 CUDA kernel accumulates the K blocks of a tile with atomics -- order-dependent; measured 07.11.:
         rel 1.1e-3), results of computations are never compared for equality
  act    (gguf) act fp16 reference path vs q8_1: rel < --tol
  swap   TRANSPORT (copies, byte equality is right): the payload exported from the arena == the payload built straight from the checkpoint's raw
         blocks (formhp_arena_1cat_raw.checkpoint_payload), landed copy exported again == the payload; then the landed copy COMPUTES like the
         loaded expert within --tol-graph
  launches  formhp-v100-launches-1107: KERNEL STARTS PER LAYER and MICROSECONDS PER LAYER for every decode bucket (--launch-buckets), per variant: the NVFP4
         fast form (--format nvfp4, the Qwen3.8 checkpoint) = one start per stage over all groups (mode all) / chunk16 (the named fallback); the sort-based forms (gguf, int4, fp8, mxfp4, NVFP4 grouped) = route kernels ON / the previous torch chain.
         starts = CUDA events of one eager decode_into (torch profiler), us = a graph of --launch-reps calls replayed; results by TOLERANCE vs the
         first variant. Prints the FE line "starts_per_layer / us_per_layer before -> after per bucket". Quick run of just this stage:
           ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nice -n 19 nvv /opt/flliper/v100/bin/python -I <this file> --format nvfp4 \\
               --ckpt <Qwen3.8 NVFP4 dir> --device 0 --layers 0,23 --experts 24 --stages launches'
  scaling  formhp-v100grouped-1110 (K1e): the V100 decode pass per bucket T (--scale-buckets, default 8,32,48,64,128,256) and VARIANT (--variants lookup,tm,grouped), with PRODUCTION-LIKE
         routing (--routing uniform512: every row picks its 10 experts uniformly over the 512; the card holds --experts 113 of them, the rest is really foreign): us per layer
         (a CUDA graph alternating the layers of --layers, so the L2 keeps nothing from the previous call), kernel starts (profiler), rel vs the fp32 reference from the checkpoint
         bits (V100Experts._fp32_reference, limit --tol), graph vs eager (limit --tol-graph), the distinct held experts the batch touched and the HBM floor of reading each once ->
         AT_PHYSICS (<= 1.15 x floor) | IMPL_GAP, and for the lookup variant n_regs / n_spills of the Triton pack kernel per tile (bs32-design question 6). Variants: lookup = the lookup
         kernels (mode all; x.grouped switched off), grouped = the K1 pass (refused as a failed stage when the load check fell back), tm = V100Experts.prefill_into at width B = T
         (the TurboMind pieces as the zero-code B0 baseline; only for T in {128, 256}). Ends with the table and the smallest T from which grouped beats lookup (= GROUPED_MIN_T). Run:
           ... --format nvfp4 --ckpt <Qwen3.8 NVFP4 dir> --device 0 --layers 0,23 --experts 113 --routing uniform512 --stages scaling --scale-buckets 8,32,48,64,128,256 --variants lookup,tm,grouped
         (v100_g4_scaling_1110.sh runs both V100 serially in a boot gap with the Xid watch.)
  one    qwen-v100-1223 (FORMHP-V100-ONE): the whole pass in one start against what serves without it, us a layer in a recorded graph over cold weights, by rows and by the number of lookups this card
         holds; each once against the fp32 reference (a row's error, limit 3e-3); 300 replays end with the same numbers and the counters at zero. NVFP4 fast form only
  time   decode_into T = 6 per layer, CUDA-graph replay (the peer's way; eager is printed too), against the HBM floor of the experts the batch
         REALLY touched (distinct held experts x bytes per expert / bandwidth) -> AT_PHYSICS | IMPL_GAP; --prof prints the top kernels
"""
import argparse
import gc
import importlib.util
import os
import sys
import time
import traceback

T0 = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.normpath(os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe"))
PIDFILE = "/run/v100-peers.pid"
#: qwen-v100-1223: the expert modules import the package by now (formhp_vram_haus, formhp_rows, the V100's forms): the tree this file lies in, under ``python -I`` too. The environment must hold what
#: flliper.srt needs (/opt/flliper/v100, the one the server starts its V100 ranks with; /opt/flliper/v100 alone has no orjson)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "python")))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def alive_pids(path):
    out = []
    try:
        for tok in open(path).read().split():
            if tok.isdigit() and os.path.exists(f"/proc/{int(tok)}"):
                out.append(int(tok))
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=("gguf", "int4", "fp8", "mxfp4", "nvfp4"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", type=int, default=0, help="CUDA index inside nvv (0 / 1 = the two V100)")
    ap.add_argument("--layers", default="0,23")
    ap.add_argument("--experts", type=int, default=24, help="held experts per layer (ids 0..N-1)")
    ap.add_argument("--tol", type=float, default=2e-2, help="rel error vs fp32 reference (kernel results are compared by tolerance)")
    ap.add_argument("--tol-graph", type=float, default=5e-3, help="rel difference graph vs eager / landed copy vs loaded expert (fp16 results)")
    ap.add_argument("--buckets", default="1,2,4,6,8,16,32,48,64", help="decode buckets whose graph capture is checked on the first layer (the peer captures them all)")
    ap.add_argument("--empty-layer", action="store_true", help="the LAST layer starts with NO expert (spare slots only): its route / graph must still exist")
    ap.add_argument("--stages", default="all", help="comma list of stages to run besides load (e.g. 'launches'); default all")
    ap.add_argument("--launch-buckets", default="1,2,4,6,8,16,32,48,64", help="buckets of the 'launches' stage (starts / us per layer)")
    ap.add_argument("--launch-reps", type=int, default=20, help="decode_into calls captured in ONE graph per timing (replay time / reps = us per layer)")
    ap.add_argument("--routing", default="batch", choices=("batch", "uniform512"),
                    help="scaling stage: 'batch' = half of the picks on held experts (the other stages' mix); 'uniform512' = every row picks its top-k uniformly over ALL experts (a held share of experts/512)")
    ap.add_argument("--scale-buckets", default="8,32,48,64,128,256", help="scaling stage: the row counts T")
    ap.add_argument("--variants", default="lookup,tm,grouped", help="scaling stage: comma list of lookup | tm | grouped")
    ap.add_argument("--scale-reps", type=int, default=20, help="scaling stage: decode_into calls captured in ONE graph per timing (layers alternate)")
    ap.add_argument("--prof", action="store_true", help="print the top CUDA kernels of one decode_into (torch profiler)")
    ap.add_argument("--budget-s", type=float, default=230.0, help="stages after this many seconds are skipped (named)")
    ap.add_argument("--pidfile", default=PIDFILE)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry", action="store_true", help="no card: load the modules, build the V100's libraries, name what is there, and stop")
    a = ap.parse_args()
    live = alive_pids(a.pidfile)
    if live:
        print(f"REFUSED: {a.pidfile} names live process(es) {live}: the production peers hold the V100 -- no V100 test now", flush=True)
        sys.exit(3)
    import torch

    F = load("formhp_v100_forms")
    X = load("formhp_v100_experts")
    if a.dry:
        LM = X.load_launch()
        g_ = F.geometry_from_checkpoint(a.ckpt)
        print(f"DRY torch {torch.__version__}, {X.V100Experts.__name__} from {X.__file__}; checkpoint {g_.n_experts} experts, hidden {g_.hidden}, top {g_.top_k}; ops in {X.DEFAULT_SO_DIR}: "
              f"{os.path.isdir(X.DEFAULT_SO_DIR)}; libraries {', '.join(os.path.basename(b(print)) for b in (LM.build, LM.build_grouped, LM.build_one))}", flush=True)
        return
    dev = torch.device("cuda", a.device)
    torch.cuda.set_device(dev)
    name = torch.cuda.get_device_name(dev)
    free0 = torch.cuda.mem_get_info(dev)[0] >> 20
    res = {"format": a.format, "card": name, "stages": {}}
    layers = [int(x) for x in a.layers.split(",")]
    state = {}

    only = None if a.stages == "all" else {t for t in a.stages.split(",") if t} | {"load"}

    def stage(nm):
        def deco(fn):
            if only is not None and nm not in only:
                return fn
            if time.perf_counter() - T0 > a.budget_s:
                res["stages"][nm] = "SKIPPED(budget)"
                print(f"[{nm}] SKIPPED (time budget {a.budget_s:.0f}s)", flush=True)
                return fn
            try:
                out = fn()
                res["stages"][nm] = out if out is not None else "ok"
            except Exception as exc:  # noqa: BLE001 -- a stage never hides the others
                res["stages"][nm] = f"ERR {type(exc).__name__}: {str(exc)[:160]}"
                print(f"[{nm}] ERR {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                if a.verbose:
                    traceback.print_exc()
            return fn
        return deco

    def rel_abs(x, ref):
        d = (x - ref).abs()
        return float(d.max()), float((x - ref).norm() / (ref.norm() + 1e-9))

    g = None
    sel = None
    x = None

    @stage("load")
    def _load():
        nonlocal sel, x, g
        sel = F.select_for_checkpoint(a.ckpt)
        if sel.format != a.format:
            raise RuntimeError(f"checkpoint is {sel.format}, asked {a.format}")
        g = sel.geometry
        print(sel.on_line("test"), flush=True)
        held = {L: list(range(a.experts)) for L in layers}
        if a.empty_layer and len(layers) > 1:
            held[layers[-1]] = []
        t = time.perf_counter()
        lad_kw = {}
        if only is None or "scaling" in only:   # the scaling stage needs the rungs up to its biggest T (one DecodeWork of the top rung; the ladder names which rungs get a view)
            lad_kw = {"decode_ladder": sorted(set(range(1, 17)) | {int(b) for b in a.scale_buckets.split(",") if b})}
        try:
            x = X.make_experts(a.ckpt, held, dev, selection=sel, spare=2, prefill_slab_tokens=512, **lad_kw)
        except Exception as exc:  # noqa: BLE001
            if "disagree" not in str(exc):
                raise
            print(f"[load] load self-check refused ({str(exc)[:200]}) -> retrying without it to still measure the rest", flush=True)
            x = X.make_experts(a.ckpt, held, dev, selection=sel, spare=2, prefill_slab_tokens=512, negative_control=False, **lad_kw)
        return f"{time.perf_counter() - t:.1f}s"

    if x is None:
        return finish(res, a, torch, {}, None)
    gen = torch.Generator().manual_seed(1)
    held = {L: list(range(a.experts)) for L in layers}
    if a.empty_layer and len(layers) > 1:
        held[layers[-1]] = []

    def ref_mats(L):
        out = {}
        for l, e in enumerate(held[L]):
            r = x.read_slot(L, l)
            if a.format == "gguf":
                tg, tu, td = x.types[L]
                out[e] = (x.ops.dequant(r["w1"], tg, x.I, x.H).float(), x.ops.dequant(r["w3"], tu, x.I, x.H).float(),
                          x.ops.dequant(r["w2"], td, x.H, x.I).float())
            elif a.format == "int4":
                def dq(st, sc, z):
                    G = x.group
                    codes = torch.stack([st & 15, st >> 4], -1).reshape(st.shape[0], -1).float()
                    return (codes - z.float().repeat_interleave(G, 1)) * sc.float().repeat_interleave(G, 1)
                out[e] = tuple(dq(*r[p]) for p in ("gate_proj", "up_proj", "down_proj"))
            else:
                out[e] = x.dequant_expert(L, l)
        return out

    def ref_moe(mats, h, ids, w):
        o = torch.zeros(h.shape[0], g.hidden, device=dev)
        for t in range(h.shape[0]):
            for j in range(ids.shape[1]):
                e = int(ids[t, j])
                if e in mats:
                    wg, wu, wd = mats[e]
                    xx = h[t].float()
                    o[t] += float(w[t, j]) * ((torch.nn.functional.silu(wg @ xx) * (wu @ xx)) @ wd.t())
        return o

    def batch(T):
        h = (torch.randn(T, g.hidden, generator=gen) * 0.5).bfloat16().to(dev)
        # half of the picks land on held experts so every lane type is exercised
        ids = torch.stack([torch.cat([torch.randperm(a.experts, generator=gen)[:g.top_k // 2],
                                      torch.randperm(g.n_experts - a.experts, generator=gen)[:g.top_k - g.top_k // 2] + a.experts])
                           for _ in range(T)]).to(dev)
        w = torch.softmax(torch.randn(T, g.top_k, generator=gen), 1).to(dev)
        return h, ids, w

    worst = {"max_abs": 0.0, "rel": 0.0}

    @stage("ref")
    def _ref():
        bad = []
        for L in layers:
            mats = ref_mats(L)
            for T in (1, 6, 64, 300):
                h, ids, w = batch(T)
                got = x.partial(L, h, ids, w)
                n = T if T <= 64 else 8
                ma, r = rel_abs(got[:n], ref_moe(mats, h[:n], ids[:n], w[:n]))
                worst["max_abs"], worst["rel"] = max(worst["max_abs"], ma), max(worst["rel"], r)
                if r >= a.tol:
                    bad.append((L, T, round(r, 4)))
                if a.verbose:
                    print(f"[ref] layer {L} T={T}: max_abs {ma:.3e} rel {r:.3e}", flush=True)
        if bad:
            raise RuntimeError(f"rel error >= {a.tol}: {bad}")
        return f"max_abs {worst['max_abs']:.3e} rel {worst['rel']:.3e}"

    gr_rel = [0.0]
    graphs = {}

    @stage("graph")
    def _graph():
        """Capture decode_into in a CUDA graph for EVERY decode bucket on the first layer (the peer captures them all: a bucket whose op is not
        capturable -- the prefill chain at 64 rows ended in a dequantise+BLAS path -- kills the boot there), T = 6 on the other layers (an empty
        layer included with --empty-layer); replay vs eager by TOLERANCE."""
        buckets = [int(b) for b in a.buckets.split(",") if b]
        jobs = [(layers[0], T) for T in buckets] + [(L, 6) for L in layers[1:]]
        worst_b = {}
        for L, T in jobs:
            wk = x.work_for(T)
            h, ids, w = batch(T)
            eager = x.decode_into(wk, L, h, ids, w).clone()
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                for _ in range(2):
                    x.decode_into(wk, L, h, ids, w)
            torch.cuda.synchronize(dev)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=s):
                x.decode_into(wk, L, h, ids, w)
            wk.out.zero_()
            gr.replay()
            torch.cuda.synchronize(dev)
            _ma, r = rel_abs(wk.out, eager)
            gr_rel[0] = max(gr_rel[0], r)
            worst_b[(L, T)] = r
            if r >= a.tol_graph:
                raise RuntimeError(f"layer {L} T={T}: graph replay vs eager rel {r:.3e} >= {a.tol_graph}")
            if T == 6 and L not in graphs:
                graphs[L] = (gr, s, h, ids, w)
        return f"{len(jobs)} captures ok (buckets {buckets}), graph_vs_eager max rel {gr_rel[0]:.2e} (tolerance {a.tol_graph})"

    tim = {}

    @stage("time")
    def _time():
        T = 6
        Fm = F
        bytes_per = Fm.expert_bytes(sel, a.ckpt)
        bw = Fm.V100_HBM2_GBS * 1e9
        out = []
        for L in layers:
            if not held[L]:
                continue
            wk = x.work_for(T)
            h, ids, w = batch(T)
            touched = len({int(e) for e in ids.flatten().tolist()} & set(held[L]))
            for _ in range(3):
                x.decode_into(wk, L, h, ids, w)
            torch.cuda.synchronize(dev)
            n = 50
            t = time.perf_counter()
            for _ in range(n):
                x.decode_into(wk, L, h, ids, w)
            torch.cuda.synchronize(dev)
            eager_ms = (time.perf_counter() - t) / n * 1e3
            gms = None
            if L in graphs:
                gr = graphs[L][0]
                t = time.perf_counter()
                for _ in range(n):
                    gr.replay()
                torch.cuda.synchronize(dev)
                gms = (time.perf_counter() - t) / n * 1e3
            floor = touched * bytes_per / bw * 1e3
            tim[L] = (eager_ms, gms, floor, touched)
            out.append(f"layer {L}: touched {touched} held experts x {bytes_per / 1e6:.2f} MB -> floor {floor:.3f} ms; eager {eager_ms:.3f} ms"
                       + (f", graph {gms:.3f} ms = x{gms / max(floor, 1e-9):.1f}" if gms is not None else ""))
            if a.prof and L == layers[0]:
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
                    x.decode_into(wk, L, h, ids, w)
                    torch.cuda.synchronize(dev)
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8, max_name_column_width=60), flush=True)
        ms = [(v[1] if v[1] is not None else v[0]) for v in tim.values()]
        fl = [v[2] for v in tim.values()]
        ratio = (sum(ms) / len(ms)) / max(sum(fl) / len(fl), 1e-9)
        print("[time] " + " | ".join(out), flush=True)
        return f"{sum(ms) / len(ms):.3f} ms/layer (graph) vs HBM floor {sum(fl) / len(fl):.3f} ms = x{ratio:.1f} " \
               f"({'AT_PHYSICS' if ratio <= 1.3 else 'IMPL_GAP'}; floor = distinct held experts the batch touched)"


    @stage("launches")
    def _launches():
        """formhp-v100-launches-1107: KERNEL STARTS PER LAYER and MICROSECONDS PER LAYER per decode bucket (the FE line's starts_per_layer /
        us_per_layer, target 60-75 us for the NVFP4 fast form). Per bucket and variant: starts = CUDA events of ONE eager decode_into under the torch
        profiler (kernels + memsets/copies: every start); us per layer = a CUDA graph of --launch-reps decode_into calls (the peer's way), replay time /
        reps; result vs the first variant by TOLERANCE (--tol-graph). Variants: NVFP4 fast form = launch mode all / its fallback chunk16; the
        sort-based forms = route kernels ON / the previous torch chain (the automatic fallback). The CORRECTNESS reference is the load-time check
        against the fp32 reference from the checkpoint bits (V100Experts._check_launch, line 'check ok'); this stage measures time and starts."""
        from torch.profiler import ProfilerActivity, profile
        L = next(l for l in layers if held[l])
        buckets = [int(b) for b in a.launch_buckets.split(",") if b]
        fast = hasattr(x, "launch_mode")
        variants = []
        if fast:  # the one mode (library) and its named fallback (1Cat ops in chunks of 16); the first variant is the comparison base here; correctness against fp32 is the load check
            variants += [("all", dict(mode="all"))] if getattr(x, "launch", None) is not None else []
            variants += [("chunk16", dict(mode="chunk16"))]
        elif hasattr(x, "_route_mod"):
            variants = [("route", dict(route=True)), ("chain", dict(route=False))]
        else:
            variants = [("as-is", {})]
        rt_mod = None

        def apply(cfg):
            nonlocal rt_mod
            if "mode" in cfg:
                x.launch_mode = cfg["mode"]
            if "route" in cfg:
                if rt_mod is None:
                    x._rt_mod = False
                    rt_mod = x._route_mod()          # None = the check refused or the route is off: then 'route' is the chain
                x._rt_mod = rt_mod if cfg["route"] else None

        rows = []
        worst = 0.0
        for T in buckets:
            wk = x.work_for(T)
            h, ids, w = batch(T)
            ref = None
            for name, cfg in variants:
                apply(cfg)
                for _ in range(2):
                    x.decode_into(wk, L, h, ids, w)
                torch.cuda.synchronize(dev)
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    x.decode_into(wk, L, h, ids, w)
                    torch.cuda.synchronize(dev)
                starts = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
                out = x.decode_into(wk, L, h, ids, w).clone()
                s = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(s):
                    for _ in range(2):
                        x.decode_into(wk, L, h, ids, w)
                torch.cuda.synchronize(dev)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=s):
                    for _ in range(a.launch_reps):
                        x.decode_into(wk, L, h, ids, w)
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize(dev)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                n = 20
                for _ in range(n):
                    gr.replay()
                e1.record()
                torch.cuda.synchronize(dev)
                us = e0.elapsed_time(e1) / n / a.launch_reps * 1e3
                del gr
                if ref is None:
                    ref = out
                    r = 0.0
                else:
                    r = rel_abs(out, ref)[1]
                worst = max(worst, r)
                promised = x.launch_starts(T) if hasattr(x, "launch_starts") and name in (variants[0][0],) else None
                rows.append((T, name, starts, us, r))
                print(f"[launches] T={T:3d} {name:12s} starts_per_layer={starts:3d} us_per_layer={us:7.1f} rel_vs_{variants[0][0]}={r:.2e}"
                      + (f" (host counts {promised})" if promised is not None else ""), flush=True)
                if r >= a.tol_graph:
                    raise RuntimeError(f"T={T} {name}: result differs from {variants[0][0]} by rel {r:.3e} >= {a.tol_graph}")
        # per bucket: the previous behaviour = the last variant; the best = the fewest us
        best = []
        for T in buckets:
            rr = [r for r in rows if r[0] == T]
            prev, top = rr[-1], min(rr, key=lambda r: r[3])
            best.append(f"T={T}: {prev[2]} starts {prev[3]:.0f} us ({prev[1]}) -> {top[2]} starts {top[3]:.0f} us ({top[1]})")
        print("[launches] FE-ZEILE starts_per_layer / us_per_layer before -> after per bucket (target 60-75 us for the NVFP4 fast form): "
              + "; ".join(best), flush=True)
        return "starts / us per layer " + "; ".join(best) + f"; worst rel {worst:.2e}"


    @stage("scaling")
    def _scaling():
        """formhp-v100grouped-1110 (K1e): see the module docstring ('scaling'). NVFP4 fast form only (the stage reads V100Experts.launch / grouped / _fp32_reference)."""
        from torch.profiler import ProfilerActivity, profile
        if not (hasattr(x, "grouped") and hasattr(x, "_fp32_reference")):
            raise RuntimeError("scaling: the NVFP4 fast form (V100Experts) only")
        Ls = [l for l in layers if held[l]]
        sbuckets = [int(b) for b in a.scale_buckets.split(",") if b]
        want = [v for v in a.variants.split(",") if v]
        bytes_per = F.expert_bytes(sel, a.ckpt)
        bw = F.V100_HBM2_GBS * 1e9
        gen2 = torch.Generator().manual_seed(7)
        saved = x.grouped
        if "grouped" in want and saved is None:
            raise RuntimeError(f"scaling: the grouped pass is not armed (load check: {getattr(x, 'grouped_check', '?')})")

        def ubatch(T):
            h = (torch.randn(T, g.hidden, generator=gen2) * 0.5).bfloat16().to(dev)
            if a.routing == "uniform512":
                ids = torch.stack([torch.randperm(g.n_experts, generator=gen2)[:g.top_k] for _ in range(T)]).to(torch.int32).to(dev)
            else:
                ids = torch.stack([torch.cat([torch.randperm(a.experts, generator=gen2)[:g.top_k // 2],
                                              torch.randperm(g.n_experts - a.experts, generator=gen2)[:g.top_k - g.top_k // 2] + a.experts])
                                   for _ in range(T)]).to(torch.int32).to(dev)
            w = torch.softmax(torch.randn(T, g.top_k, generator=gen2), 1).float().to(dev)
            return h, ids.contiguous(), w

        def pack_regs():
            """n_regs / n_spills of the Triton pack kernel per compiled tile (the lookup path's cost question): best effort over Triton's cache layouts."""
            out = []
            try:
                jf = X._v100_decode_pack
                dc = getattr(jf, "device_caches", None)
                caches = []
                if dc:
                    caches = [(k, (v[0] if isinstance(v, tuple) else v)) for k, v in dc.items()]
                elif getattr(jf, "cache", None):
                    caches = [(k, v) for k, v in jf.cache.items()]
                for dk, kc in caches:
                    for key, ck in (kc.items() if hasattr(kc, "items") else []):
                        if hasattr(ck, "n_regs"):
                            out.append(f"dev{dk}:regs={ck.n_regs},spills={ck.n_spills}")
            except Exception as exc:  # noqa: BLE001
                return f"n/a ({type(exc).__name__})"
            return ";".join(out) or "n/a"

        def run_call(variant, wk, L, h, ids, w, n_dev):
            if variant == "tm":
                return x.prefill_into(L, h, ids, w, n_dev, x.g2l)
            return x.decode_into(wk, L, h, ids, w)

        table, bad = {}, []
        for T in sbuckets:
            h, ids, w = ubatch(T)
            wk = x.work_for(T)
            n_dev = torch.full((), T, dtype=x.pf_tok.dtype, device=dev)
            touched = sum(len({int(e) for e in ids.flatten().tolist()} & set(held[L])) for L in Ls) / len(Ls)
            floor_us = touched * bytes_per / bw * 1e6
            subset0 = sorted({int(e) for e in ids.flatten().tolist()} & set(held[Ls[0]]))
            ref = x._fp32_reference(Ls[0], subset0, h, ids, w) if subset0 else None
            for variant in want:
                if variant == "tm" and (T not in (128, 256) or not getattr(x, "pf_graph", False) or T > x.slab):
                    continue
                x.grouped = saved if variant == "grouped" else None
                if variant == "grouped" and not x._grouped_takes(wk, h, ids, w):
                    raise RuntimeError(f"scaling: T={T} does not take the grouped pass (min_t {x.grouped_min_t}, pack buffers {'yes' if wk.pk is not None else 'no'})")
                for _ in range(2):
                    for L in Ls:
                        run_call(variant, wk, L, h, ids, w, n_dev)
                torch.cuda.synchronize(dev)
                eager = run_call(variant, wk, Ls[0], h, ids, w, n_dev).clone()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    run_call(variant, wk, Ls[0], h, ids, w, n_dev)
                    torch.cuda.synchronize(dev)
                starts = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
                rel_ref = float((eager.float() - ref).norm() / max(float(ref.norm()), 1e-12)) if ref is not None else float("nan")
                s_ = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(s_):
                    for L in Ls:
                        run_call(variant, wk, L, h, ids, w, n_dev)
                torch.cuda.synchronize(dev)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=s_):
                    for i in range(a.scale_reps):
                        o = run_call(variant, wk, Ls[i % len(Ls)], h, ids, w, n_dev)
                gr.replay()
                torch.cuda.synchronize(dev)
                o_graph = o[:T].clone()      # the output buffer is static: copy it BEFORE the eager call below overwrites it
                o_eager = run_call(variant, wk, Ls[(a.scale_reps - 1) % len(Ls)], h, ids, w, n_dev)[:T].clone()
                torch.cuda.synchronize(dev)
                rel_gr = rel_abs(o_graph.float(), o_eager.float())[1]
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize(dev)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                n = 20
                for _ in range(n):
                    gr.replay()
                e1.record()
                torch.cuda.synchronize(dev)
                us = e0.elapsed_time(e1) / n / a.scale_reps * 1e3
                del gr
                ratio = us / max(floor_us, 1e-9)
                verdict = "AT_PHYSICS" if ratio <= 1.15 else "IMPL_GAP"
                table[(T, variant)] = us
                extra = f" pack_kernel={pack_regs()}" if variant == "lookup" else ""
                print(f"[scaling] T={T:3d} {variant:8s} us_per_layer={us:8.1f} starts={starts:3d} rel_vs_fp32={rel_ref:.2e} graph_vs_eager={rel_gr:.2e} "
                      f"touched={touched:.1f} floor_us={floor_us:.1f} x{ratio:.2f} {verdict}{extra}", flush=True)
                if rel_ref == rel_ref and rel_ref >= a.tol:
                    bad.append(f"T={T} {variant}: rel vs fp32 {rel_ref:.3e} >= {a.tol}")
                if rel_gr >= a.tol_graph:
                    bad.append(f"T={T} {variant}: graph vs eager {rel_gr:.3e} >= {a.tol_graph}")
        x.grouped = saved
        wins = [T for T in sbuckets if (T, "grouped") in table and (T, "lookup") in table and table[(T, "grouped")] < table[(T, "lookup")]]
        loses = [T for T in sbuckets if (T, "grouped") in table and (T, "lookup") in table and table[(T, "grouped")] >= table[(T, "lookup")]]
        min_t = next((T for T in sbuckets if T in wins and all(U in wins for U in sbuckets if U >= T and (U, "grouped") in table)), None)
        summary = "; ".join(f"T={T}: " + " ".join(f"{v}={table[(T, v)]:.0f}us" for v in want if (T, v) in table) for T in sbuckets)
        print(f"[scaling] us per layer: {summary}", flush=True)
        print(f"[scaling] GROUPED_MIN_T candidate: smallest T from which grouped beats lookup at every larger T = {min_t} (seed {x.grouped_min_t}); grouped wins at {wins}, loses at {loses}", flush=True)
        if bad:
            raise RuntimeError("; ".join(bad))
        return f"{summary}; min_t candidate {min_t}"

    @stage("one")
    def _one():
        """qwen-v100-1223 (FORMHP-V100-ONE): see the module docstring ('one')."""
        LM = X.load_launch()
        if getattr(x, "one", None) is None:
            raise RuntimeError("the one-start pass is not armed: see its line above")
        Ls, gen3, passes, was, bad, best = [l for l in layers if held[l]], torch.Generator().manual_seed(31), 24, x.one_rungs, [], {}
        print(f"[one] the start's own race: serves rows {sorted(was)}; us a layer {({t: tuple(round(v, 1) for v in u) for t, u in sorted(x.one_us.items())})}", flush=True)

        def window(L, T, hits):
            """``hits`` lookups on experts of this card, no expert twice in a row."""
            other = torch.arange(a.experts, g.n_experts)
            ids = torch.stack([other[torch.randperm(other.numel(), generator=gen3)[:10]] for _ in range(T)])
            for i in torch.randperm(T * 10, generator=gen3)[:hits].tolist():
                t, j = divmod(i, 10)
                free = [e for e in torch.randperm(a.experts, generator=gen3).tolist() if e not in ids[t].tolist()]
                ids[t, j] = free[0]
            return (torch.randn(T, g.hidden, generator=gen3).bfloat16().to(dev), ids.to(torch.int32).to(dev).contiguous(), (torch.rand(T, 10, generator=gen3) + 0.05).to(dev))

        for T, hits in ((8, 4), (8, 2), (8, 1), (8, 0), (8, 8), (8, 16), (16, 8), (16, 24), (32, 16), (32, 48), (64, 32), (64, 96)):
            if T not in x.work:
                continue
            wk, draws, us, err = x.work_for(T), [(Ls[i % len(Ls)], *window(Ls[i % len(Ls)], T, hits)) for i in range(passes)], [], []
            L0, h0, ids0, w0 = draws[0]
            mine = sorted({int(e) for e in ids0.flatten().tolist()} & set(held[L0]))
            ref = x._fp32_reference(L0, mine, h0, ids0, w0)
            floor = max(float(ref.norm(dim=1).mean()), 1e-12)
            for one in (False, True):
                x.one_rungs = frozenset((T,)) if one else frozenset()
                got = x.decode_into(wk, L0, h0, ids0, w0).clone()
                torch.cuda.synchronize(dev)
                err.append(float(((got.float() - ref).norm(dim=1) / torch.clamp(ref.norm(dim=1), min=floor)).max()) if mine else float(got.abs().max()))
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    for L, h, ids, w in draws:
                        o = x.decode_into(wk, L, h, ids, w)
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
                gr.replay()
                for i, e in enumerate(ev):
                    e.record()
                    if i < 9:
                        gr.replay()
                torch.cuda.synchronize(dev)
                us.append(sorted(p.elapsed_time(q) for p, q in zip(ev[:-1], ev[1:]))[4] * 1e3 / passes)
                if one and (T, hits) in ((8, 4), (64, 96)):
                    last = o.clone()
                    for _ in range(300):
                        gr.replay()
                    torch.cuda.synchronize(dev)
                    if not rel_abs(o.float(), last.float())[1] < 1e-3 or x.one_words.tolist() != [0, 0]:
                        bad.append(f"T={T} hits={hits}: after 300 replays another result or counters {x.one_words.tolist()}")
                del gr
            best[(T, hits)] = us
            print(f"[one] {T:2d} rows {hits:3d} hits: four starts {us[0]:6.1f} us a layer, one start {us[1]:6.1f} ({us[1] - us[0]:+6.1f}); a row's error against fp32 {err[0]:.1e} / {err[1]:.1e}", flush=True)
            if not err[1] < 3e-3:
                bad.append(f"T={T} hits={hits}: error {err[1]:.2e}")
        x.one_rungs = was
        if bad:
            raise RuntimeError("; ".join(bad))
        return "us a layer, four starts -> one: " + "; ".join(f"{t}/{n} {u[0]:.0f}->{u[1]:.0f}" for (t, n), u in best.items())

    if a.format == "gguf":
        @stage("act")
        def _act():
            sel16 = F.select_for_checkpoint(a.ckpt, env={F.ACT_ENV: "gguf=fp16"})
            sub = {layers[0]: held[layers[0]][:4]}
            x16 = X.make_experts(a.ckpt, sub, dev, selection=sel16, prefill_slab_tokens=128)
            xq = X.make_experts(a.ckpt, sub, dev, selection=sel, prefill_slab_tokens=128)
            h, ids, w = batch(3)
            ids = ids % 4
            ma, r = rel_abs(x16.partial(layers[0], h, ids, w), xq.partial(layers[0], h, ids, w))
            del x16, xq
            if r >= a.tol:
                raise RuntimeError(f"act fp16 vs q8_1 rel {r:.3e}")
            return f"fp16 vs q8_1 max_abs {ma:.3e} rel {r:.3e}"

    @stage("swap")
    def _swap():
        Ing = load("formhp_arena_1cat_raw")
        ing = Ing.V100RawIngest(x, log=lambda s: None)
        rep = ing.selftest()
        L = layers[0]
        e0 = held[L][0]
        pay = ing.export_payload(L, e0).clone()
        ck_pay = Ing.checkpoint_payload(sel, a.ckpt, L, e0, codec=ing.codec).to(dev)
        n = ck_pay.numel()
        if not bool((pay[:n] == ck_pay).all()):
            raise RuntimeError("TRANSPORT: the payload exported from the arena differs from the one built from the checkpoint's raw blocks "
                               f"({int((pay[:n] != ck_pay).sum())} of {n} bytes)")
        f = next(e for e in range(g.n_experts) if ing.local_of(L, e) is None)
        ing.ingest_payload(L, f, pay, publish=True)
        again = ing.export_payload(L, f)
        if not bool((again[:n] == pay[:n]).all()):
            raise RuntimeError("TRANSPORT: the landed copy exported again differs from the payload it was landed from")
        h, ids, w = batch(2)
        ids = torch.full_like(ids, held[L][-1] + 100)
        ids[:, 0] = e0
        w = torch.zeros_like(w)
        w[:, 0] = 1.0
        ids2 = ids.clone()
        ids2[:, 0] = f
        _ma, r = rel_abs(x.partial(L, h, ids2, w), x.partial(L, h, ids, w))
        if r >= a.tol_graph:
            raise RuntimeError(f"landed copy vs loaded expert rel {r:.3e} >= {a.tol_graph}")
        return f"selftest ok; transport bytes equal (arena export == checkpoint payload == re-export, {n} B); landed copy computes like the loaded one rel {r:.1e}"

    x = None          # the experts / arenas and the captured graphs are dropped BEFORE the cleanup line is measured
    graphs.clear()
    return finish(res, a, torch, {}, tim)


def finish(res, a, torch, holder, tim):
    ok = all(not str(v).startswith(("ERR", "SKIPPED")) for v in res["stages"].values()) and bool(res["stages"])
    for k, v in res["stages"].items():
        print(f"[{k}] {v}", flush=True)
    print("RESULT format=%s card=%r ok=%s elapsed=%.0fs %s" % (
        a.format, res["card"], ok, time.perf_counter() - T0, " | ".join(f"{k}: {v}" for k, v in res["stages"].items())), flush=True)
    # clean exit: the arenas / graphs are dropped first; the CUDA context itself (~130-150 MiB on a V100: kernels, streams, allocator pools) lives
    # until the process exits -- nvidia-smi shows 0 MiB after it (measured 07.11.)
    try:
        for k in list(holder):
            holder[k] = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print("CLEANUP: tensors of this process %d MiB, allocator cache %d MiB; the rest of the %d MiB the card shows in use is the CUDA context "
              "(freed at process exit)" % (torch.cuda.memory_allocated() >> 20, torch.cuda.memory_reserved() >> 20, (total - free) >> 20), flush=True)
    except Exception:  # noqa: BLE001
        pass
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
