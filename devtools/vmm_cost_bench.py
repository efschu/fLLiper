#!/usr/bin/env python3
"""formhp-mapup-fast-1107: what do cuMemCreate / cuMemMap / cuMemSetAccess / cuMemUnmap / cuMemRelease cost on THIS card and driver,
per call and per 2-MiB cell, with the cells as 2-MiB handles (the arena's lattice) against merged handles, 1..N threads, idle or under load?

Needs a gpuq window (book `mib` = --mib + context; the bench maps that many MiB). Plain ctypes on libcuda: no torch needed (--busy uses
torch only if importable). One JSON line per case.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvml idx> python3 devtools/vmm_cost_bench.py --gpuq-window <id> --mib 1024 --run 12 --threads 1,2,4 [--busy]

Cases (same bytes, same number of allocations): per-cell (every 2-MiB cell its own handle + mapping, one SetAccess per run of adjacent
cells = what tms patch 7 does), merged (one handle + one mapping + one SetAccess per run = the floor a design without cell handles
reaches).  If merged is >= ~8x cheaper per MiB the cost is per mapping, not per byte (GMLake table: SetAccess 96.8 -> 8.2 at 2 -> 128 MiB chunks).
"""
import argparse, ctypes, json, threading, time

cu = None  # libcuda is loaded only after the window guard (review F3)
G = 2 << 20


class Prop(ctypes.Structure):
    # CUmemAllocationProp: type, requestedHandleTypes, location{type, id}, win32HandleMetaData, allocFlags{compressionType u8,
    # gpuDirectRDMACapable u8, usage u16, reserved u8[4]} (review F3: allocFlags is 1+1+2+4 bytes)
    _fields_ = [("type", ctypes.c_int), ("reqHandle", ctypes.c_int), ("locType", ctypes.c_int), ("locId", ctypes.c_int),
                ("win32", ctypes.c_void_p), ("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class Acc(ctypes.Structure):
    _fields_ = [("locType", ctypes.c_int), ("locId", ctypes.c_int), ("flags", ctypes.c_int)]


def ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} rc={rc}")


def run_case(dev, ctx, n_alloc, cells_per_alloc, merged, threads):
    prop = Prop(); prop.type = 1; prop.locType = 1; prop.locId = dev
    acc = Acc(1, dev, 3)
    size = cells_per_alloc * G
    vas = []
    for _ in range(n_alloc):
        va = ctypes.c_ulonglong(); ck(cu.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(size), ctypes.c_size_t(0), ctypes.c_ulonglong(0), ctypes.c_ulonglong(0)), "reserve"); vas.append(va.value)
    t = {k: 0.0 for k in ("create", "map", "access", "unmap", "release")}
    n = {k: 0 for k in t}
    lock = threading.Lock()
    handles = {}

    def timed(key, fn, cnt=1):
        t0 = time.perf_counter(); fn(); d = time.perf_counter() - t0
        with lock:
            t[key] += d; n[key] += cnt

    def up(i):
        va = vas[i]; hs = []
        pieces = [(0, size)] if merged else [(c * G, G) for c in range(cells_per_alloc)]
        for off, ln in pieces:
            h = ctypes.c_ulonglong()
            timed("create", lambda: ck(cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(ln), ctypes.byref(prop), ctypes.c_ulonglong(0)), "create"))
            timed("map", lambda: ck(cu.cuMemMap(ctypes.c_ulonglong(va + off), ctypes.c_size_t(ln), ctypes.c_size_t(0), h, ctypes.c_ulonglong(0)), "map"))
            hs.append((off, ln, h))
        timed("access", lambda: ck(cu.cuMemSetAccess(ctypes.c_ulonglong(va), ctypes.c_size_t(size), ctypes.byref(acc), ctypes.c_size_t(1)), "access"))
        handles[i] = hs

    def down(i):
        va = vas[i]
        for off, ln, h in handles[i]:
            timed("unmap", lambda: ck(cu.cuMemUnmap(ctypes.c_ulonglong(va + off), ctypes.c_size_t(ln)), "unmap"))
            timed("release", lambda: ck(cu.cuMemRelease(h), "release"))

    def par(fn):
        t0 = time.perf_counter()
        ths = [threading.Thread(target=lambda r=r: [fn(i) for i in range(r, n_alloc, threads)]) for r in range(threads)]
        for x in ths: x.start()
        for x in ths: x.join()
        return (time.perf_counter() - t0) * 1e3

    def th():  # a thread needs the context current
        cu.cuCtxSetCurrent(ctx)

    _fn = {}
    def wrap(fn):
        def w(i):
            cu.cuCtxSetCurrent(ctx); fn(i)
        return w

    up_ms = par(wrap(up)); down_ms = par(wrap(down))
    for va in vas:
        cu.cuMemAddressFree(ctypes.c_ulonglong(va), ctypes.c_size_t(size))
    cells = n_alloc * cells_per_alloc
    return {"merged": merged, "threads": threads, "allocs": n_alloc, "cells": cells, "mib": cells * 2, "up_wall_ms": round(up_ms, 2), "down_wall_ms": round(down_ms, 2),
            **{f"{k}_ms_sum": round(v * 1e3, 2) for k, v in t.items()}, **{f"{k}_calls": c for k, c in n.items()},
            "access_us_per_cell": round(t["access"] * 1e6 / cells, 2), "create_us_per_cell": round(t["create"] * 1e6 / cells, 2) if not merged else None}


def window_guard(window_id):
    """Review F3: no CUDA call before the gpuq window is proven. The window must be RUNNING (GET /api/v1/bookings/<id>), exactly ONE card is
    visible (CUDA_VISIBLE_DEVICES = one NVML index; CUDA_DEVICE_ORDER=PCI_BUS_ID so the CUDA index IS the NVML index) and that card is one of
    the window's cards. Anything else: exit 2, nothing touched."""
    import os, sys, urllib.request

    def die(why):
        print(f"vmm_cost_bench: refused ({why}); no GPU access without a running gpuq window on exactly this one card", file=sys.stderr)
        sys.exit(2)

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    toks = [t.strip() for t in vis.split(",") if t.strip()]
    if len(toks) != 1 or not toks[0].isdigit():
        die(f"CUDA_VISIBLE_DEVICES must be exactly one NVML index, is {vis!r}")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        die("CUDA_DEVICE_ORDER=PCI_BUS_ID is required (the index must be the NVML index)")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:8770/api/v1/bookings/{window_id}", timeout=5) as r:
            b = json.loads(r.read().decode())
    except Exception as exc:  # noqa: BLE001
        die(f"gpuq booking {window_id} not readable: {type(exc).__name__}: {exc}")
    if b.get("state") != "running":
        die(f"window {window_id} is {b.get('state')!r}, not running")
    if int(toks[0]) not in [int(c) for c in b.get("cards", [])]:
        die(f"card {toks[0]} is not one of window {window_id}'s cards {b.get('cards')}")
    return int(toks[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=1024); ap.add_argument("--run", type=int, default=12, help="cells per allocation")
    ap.add_argument("--allocs", type=int, default=0, help="default: mib/2/run"); ap.add_argument("--threads", default="1")
    ap.add_argument("--busy", action="store_true", help="a torch matmul loop on another stream during the cases (needs torch)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gpuq-window", required=True, help="id of the RUNNING gpuq window that covers this card (no window, no GPU)")
    a = ap.parse_args()
    window_guard(a.gpuq_window)
    global cu
    cu = ctypes.CDLL("libcuda.so.1")
    ck(cu.cuInit(0), "init"); dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "dev")
    ctx = ctypes.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "ctx"); cu.cuCtxSetCurrent(ctx)
    stop = threading.Event()
    if a.busy:
        import torch
        x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        def burn():
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                while not stop.is_set():
                    for _ in range(8): x @ x
                    s.synchronize()
        threading.Thread(target=burn, daemon=True).start(); time.sleep(1.0)
    n_alloc = a.allocs or max(1, a.mib // 2 // a.run)
    for thr in [int(v) for v in a.threads.split(",")]:
        for merged in (False, True):
            for r in range(a.reps):
                out = run_case(dev.value, ctx, n_alloc, a.run, merged, thr); out.update(busy=bool(a.busy), rep=r)
                print(json.dumps(out), flush=True)
    stop.set()


if __name__ == "__main__":
    main()
