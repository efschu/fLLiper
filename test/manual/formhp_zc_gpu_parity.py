#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-zc-1027: GPU parity + rate check of the zero-copy assist kernel (formhp_csrc/formhp_zc_kernels.cu) -- run it in a boot gap.

    PYTHONPATH=python python test/manual/formhp_zc_gpu_parity.py --devices 0,1,2 [--experts 48] [--tokens 7] [--reps 10]

Per device (by NVML/CUDA index as torch sees it; the script prints the name):
  1. PARITY on small inputs: 3 experts x 6 rows with multi-slot rows, weights read from PINNED HOST memory through the mapped device
     pointer, against (a) the host build of the same arithmetic (formhp_zc_sim, bit-identical to the AVX2 door: every element but
     the shared exp (formhp_det_exp.h, formhp-zca16-1029) every element must match bit for bit, eq == 1.0) and (b) the AVX2 door kernel
     itself (expert_forward_single + the ascending-k combine);
  2. the host memory FORMS: torch pinned (cudaHostAlloc) and an anonymous mmap registered with cudaHostRegister -- once with the
     production flag (Portable only, formhp_cold_stream.pin_cold_arenas) and once Portable|Mapped -- does the driver give a device
     pointer for each? (stage B needs the arena's flag right);
  3. RATE: --experts experts x --tokens tokens read over PCIe per call, CUDA-event ms, GB/s of expert bytes -- each device ALONE and
     all devices AT ONCE (threads; the three cards share one switch uplink -- the concurrent numbers are the ones the split uses).
VRAM: < 300 MiB per device (workspace + activations); host: ~2.8 MB per expert. Exit code 0 = parity passed on every device.
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import sys
import threading
import time

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A
from flliper.srt.layers.moe import formhp_zc as Z

N_EMBD, N_FF = 2560, 640
GU_BYTES = 2 * N_FF * (N_EMBD // 64) * 36
DN_BYTES = N_EMBD * (N_FF // 64) * 36


def rand_expert_bytes(g):
    from flliper.srt import formhp_expert_format as _ef

    if _ef.current().zc_wfmt == 1:  # formhp-expfmt-1030 (--format int4g128): ggml-i4 rows (fp32 group scales, sg = su = sd = 1)
        e = A.synthetic_i4_expert(N_EMBD, N_FF, g)
        return e.gu.clone(), e.down.clone()
    gu = torch.randint(0, 256, (2 * N_FF, N_EMBD // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (N_EMBD, N_FF // 64, 36), dtype=torch.uint8, generator=g)
    for t in (gu, dn):
        t[..., :4] = torch.randint(40, 80, t[..., :4].shape, dtype=torch.uint8, generator=g)
    return gu, dn


class HostArena:
    """``n`` experts in one host mapping: 'torch' = torch pinned memory, 'mmap-portable' / 'mmap-mapped' = an anonymous mmap
    registered with cudaHostRegister (flags 1 / 1|2). Row r: gu at r*rec, down at r*rec + GU_BYTES (page-aligned record)."""

    def __init__(self, form: str, n: int, g):
        self.form, self.n = form, n
        self.rec = ((GU_BYTES + DN_BYTES + 4095) // 4096) * 4096
        size = self.rec * n
        self.registered = False
        if form == "torch":
            self.buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            self.mm = None
        else:
            self.mm = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            self.buf = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.experts = []
        for r in range(n):
            gu, dn = rand_expert_bytes(g)
            a = r * self.rec
            self.buf[a:a + GU_BYTES].copy_(gu.reshape(-1))
            self.buf[a + GU_BYTES:a + GU_BYTES + DN_BYTES].copy_(dn.reshape(-1))
            self.experts.append(A.ExpertGGML(self.buf[a:a + GU_BYTES].view(gu.shape), self.buf[a + GU_BYTES:a + GU_BYTES + DN_BYTES]
                                             .view(dn.shape), 0.02 + 0.001 * r, 0.03, 0.05))
        if self.mm is not None:
            flags = 1 if form == "mmap-portable" else 3
            err = torch.cuda.cudart().cudaHostRegister(self.buf.data_ptr(), size, flags)
            code = int(getattr(err, "value", err))
            self.registered = code == 0
            self.register_error = code

    def device_ptrs(self, L, r):
        e = self.experts[r]
        return int(L.formhp_zc_device_pointer(ctypes.c_void_p(e.gu.data_ptr()))), \
            int(L.formhp_zc_device_pointer(ctypes.c_void_p(e.down.data_ptr())))

    def close(self):
        if self.mm is not None and self.registered:
            torch.cuda.cudart().cudaHostUnregister(self.buf.data_ptr())


def run_device(L, dev, x, split_part, gu_ptrs, dn_ptrs, scales, keep):
    """One assist call on ``dev``; returns (out fp32 [rows, n_embd] on the host, ms)."""
    torch.cuda.set_device(dev)
    p = split_part
    n_rows = int(x.shape[0])
    n_items, n_ent = len(gu_ptrs), int(p["ent_tok"].shape[0])
    d = torch.device("cuda", dev)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(d)  # noqa: E731
    xs = x.to(d)
    arrs = {
        "gu": t(np.array(gu_ptrs, np.uint64).view(np.int64), torch.int64), "dn": t(np.array(dn_ptrs, np.uint64).view(np.int64), torch.int64),
        "sg": t([s[0] for s in scales], torch.float32), "su": t([s[1] for s in scales], torch.float32),
        "sd": t([s[2] for s in scales], torch.float32), "is": t(p["item_start"], torch.int32), "ic": t(p["item_count"], torch.int32),
        "et": t(p["ent_tok"], torch.int32), "ew": t(p["ent_w"], torch.float32), "rp": t(p["row_ptr"], torch.int32),
        "re": t(p["row_ent"], torch.int32),
        "q": torch.empty(n_rows * N_EMBD, dtype=torch.int8, device=d), "dq": torch.empty(n_rows * N_EMBD // 32, device=d),
        "h": torch.empty(max(1, n_ent) * N_FF, device=d), "hq": torch.empty(max(1, n_ent) * N_FF, dtype=torch.int8, device=d),
        "hd": torch.empty(max(1, n_ent) * N_FF // 32, device=d), "y": torch.empty(max(1, n_ent) * N_EMBD, device=d),
        "out": torch.empty(n_rows, N_EMBD, device=d),
    }
    keep.append((xs, arrs))
    a = Z.ZcArgs(x=xs.data_ptr(), n_rows=n_rows, n_embd=N_EMBD, n_ff=N_FF, n_items=n_items, n_ent=n_ent, a16=Z.zc_word(int(Z.zc_a16()), Z.zc_wfmt()),
                 gu_ptr=arrs["gu"].data_ptr(), down_ptr=arrs["dn"].data_ptr(), sg=arrs["sg"].data_ptr(), su=arrs["su"].data_ptr(),
                 sd=arrs["sd"].data_ptr(), item_start=arrs["is"].data_ptr(), item_count=arrs["ic"].data_ptr(),
                 ent_tok=arrs["et"].data_ptr(), ent_w=arrs["ew"].data_ptr(), row_ptr=arrs["rp"].data_ptr(),
                 row_ent=arrs["re"].data_ptr(), ws_q=arrs["q"].data_ptr(), ws_dq=arrs["dq"].data_ptr(), ws_h=arrs["h"].data_ptr(),
                 ws_hq=arrs["hq"].data_ptr(), ws_hd=arrs["hd"].data_ptr(), ws_y=arrs["y"].data_ptr(), out=arrs["out"].data_ptr())
    s = torch.cuda.current_stream(d)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(s)
    rc = L.formhp_zc_run(ctypes.byref(a), ctypes.c_void_p(s.cuda_stream))
    e1.record(s)
    e1.synchronize()
    if rc != 0:
        raise RuntimeError(f"formhp_zc_run rc={rc} on cuda:{dev}")
    return arrs["out"].cpu(), e0.elapsed_time(e1)


def parity(L, S, dev, arena, g):
    T, K = 6, 4
    x = (torch.randn(T, N_EMBD, generator=g) * 0.5).to(torch.bfloat16)
    ids = np.array([[0, -1, 1, 2], [2, 0, -1, -1], [-1, -1, -1, -1], [1, 1, 0, 2], [0, 2, -1, 1], [-1, 2, -1, -1]], np.int32)
    w = (np.arange(T * K, dtype=np.float32).reshape(T, K) * 0.07 + 0.1).astype(np.float32)
    sp = Z.build_split(ids, w, np.array([Z.OWNER_HOST] * 3))
    p = sp.parts[Z.OWNER_HOST]
    items = [int(r) for r in p["items"]]
    ptrs = [arena.device_ptrs(L, r) for r in items]
    if any(a == 0 or b == 0 for a, b in ptrs):
        return False, f"no device pointer for the {arena.form} arena"
    scales = [(arena.experts[r].sg, arena.experts[r].su, arena.experts[r].sd) for r in items]
    keep = []
    out, _ms = run_device(L, dev, x, p, [a for a, _ in ptrs], [b for _, b in ptrs], scales, keep)
    # (a) the host build of the same arithmetic
    ref = torch.empty_like(out)
    arr = lambda ct, v: (ct * len(v))(*v)  # noqa: E731
    ew = torch.from_numpy(p["ent_w"].copy())
    S.formhp_zc_sim_run(x.view(torch.int16).data_ptr(), T, N_EMBD, N_FF, len(items),
                        arr(ctypes.c_uint64, [arena.experts[r].gu.data_ptr() for r in items]),
                        arr(ctypes.c_uint64, [arena.experts[r].down.data_ptr() for r in items]),
                        arr(ctypes.c_float, [s[0] for s in scales]), arr(ctypes.c_float, [s[1] for s in scales]),
                        arr(ctypes.c_float, [s[2] for s in scales]), arr(ctypes.c_int32, p["item_start"].tolist()),
                        arr(ctypes.c_int32, p["item_count"].tolist()), arr(ctypes.c_int32, p["ent_tok"].tolist()), ew.data_ptr(),
                        arr(ctypes.c_int32, p["row_ptr"].tolist()), arr(ctypes.c_int32, p["row_ent"].tolist()), ref.data_ptr(),
                        Z.zc_word(int(Z.zc_a16()), Z.zc_wfmt()))
    eq = float((out.view(torch.int32) == ref.view(torch.int32)).double().mean())
    den = ref.abs().max().clamp_min(1e-30)
    rel = float(((out - ref).abs().max() / den))
    # (b) the AVX2 door kernel (expert_forward_single) + the ascending-k combine
    ys = {r: A.expert_forward_single(arena.experts[r], x.float()) for r in items}
    door = torch.zeros(T, N_EMBD, dtype=torch.float64)
    for r in range(T):
        first = True
        for k in range(K):
            if ids[r, k] < 0:
                continue
            term = float(w[r, k]) * ys[int(ids[r, k])][r].double()
            door[r] = term.float().double() if first else (door[r] + term).float().double()
            first = False
    rel_door = float((out.double() - door).abs().max() / door.abs().max().clamp_min(1e-30))
    # formhp-zca16-1029 (Q1 MUSS 1): with the shared exp (formhp_det_exp.h) the device is the host build bit for bit: eq must be 1.0
    ok = eq == 1.0 and rel_door < 1e-5
    return ok, f"bit-equal vs host build {eq * 100:.3f}% max_rel {rel:.2e}; vs AVX2 door max_rel {rel_door:.2e}"


def det_exp_parity(L, S, dev, n: int = 1 << 22) -> tuple:
    """formhp-zca16-1029 (Q1 MUSS 1): formhp_det_expf on THIS card against the host build over a sweep (normal / uniform / edges):
    every bit equal."""
    L.formhp_zc_det_exp_probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    L.formhp_zc_det_exp_probe.restype = ctypes.c_int
    S.formhp_zc_sim_det_expf.argtypes = [ctypes.c_float]
    S.formhp_zc_sim_det_expf.restype = ctypes.c_float
    rng = np.random.default_rng(1029)
    edges = np.array([-87.33654, -87.3365, 88.72283, 88.72284, 0.0, -0.0, 1e-30, -1e-30, np.inf, -np.inf, np.nan], np.float32)
    xs = np.concatenate([rng.normal(0, 3, n // 2), rng.uniform(-90, 90, n // 2)]).astype(np.float32)
    xs = np.concatenate([edges, xs])
    xd = torch.from_numpy(xs).to(f"cuda:{dev}")
    yd = torch.empty_like(xd)
    with torch.cuda.device(dev):
        rc = L.formhp_zc_det_exp_probe(xd.data_ptr(), yd.data_ptr(), int(xs.size), torch.cuda.current_stream(dev).cuda_stream)
        torch.cuda.synchronize(dev)
    if rc != 0:
        return False, f"probe rc={rc}"
    ref = np.array([S.formhp_zc_sim_det_expf(float(v)) for v in xs[:200000]], np.float32)  # the host build (ctypes: a subset)
    got = yd.cpu().numpy()
    nan_ok = np.isnan(got[:200000]) == np.isnan(ref)
    same = (got[:200000].view(np.uint32) == ref.view(np.uint32)) | (np.isnan(got[:200000]) & np.isnan(ref))
    return bool(same.all() and nan_ok.all()), f"{int(same.sum())}/{same.size} bit-equal (host build), {xs.size} evaluated on the card"


def rate(L, dev, arena, n_exp, tokens, reps, g, results, key):
    T = tokens
    x = (torch.randn(T, N_EMBD, generator=g) * 0.5).to(torch.bfloat16)
    ids = np.tile(np.arange(n_exp, dtype=np.int32), (T, 1))[:, :n_exp]
    ids = ids[:, :min(n_exp, 64)]
    w = np.full(ids.shape, 1.0 / ids.shape[1], np.float32)
    sp = Z.build_split(ids, w, np.array([Z.OWNER_HOST] * n_exp))
    p = sp.parts[Z.OWNER_HOST]
    items = [int(r) for r in p["items"]]
    ptrs = [arena.device_ptrs(L, r) for r in items]
    scales = [(arena.experts[r].sg, arena.experts[r].su, arena.experts[r].sd) for r in items]
    keep = []
    ms = []
    for _ in range(reps):
        _o, t = run_device(L, dev, x, p, [a for a, _ in ptrs], [b for _, b in ptrs], scales, keep)
        ms.append(t)
    best = float(np.median(ms[1:] if len(ms) > 1 else ms))
    nbytes = len(items) * (GU_BYTES + DN_BYTES)
    results[key] = (best, nbytes / (best * 1e-3) / 1e9)


def peer_split_parity(L, dev, g) -> tuple:
    """formhp-zc3-1027: the 3080 split kernel against peer_split_reference on a page-locked board the HOST edits between launches (the
    kernel's volatile reads must see every edit: no L2 line of an earlier round), announced / not announced, both tables."""
    import numpy as np

    Lr, R, T, k = 4, 64, 6, 8
    ring = torch.zeros(Z.ZC_RING, dtype=torch.int64, pin_memory=True)
    owner = torch.zeros((2, Lr, R), dtype=torch.int8, pin_memory=True)
    scale = torch.rand((3, Lr, R), generator=g, dtype=torch.float32).pin_memory()
    dp = lambda t: int(L.formhp_zc_device_pointer(ctypes.c_void_p(t.data_ptr())))  # noqa: E731
    pr, po, ps = dp(ring), dp(owner), dp(scale)
    if 0 in (pr, po, ps):
        return False, "page-locked board not mapped"
    d = torch.device("cuda", dev)
    tabs = [torch.zeros((Lr, R), dtype=torch.float32, device=d) for _ in range(3)]
    out = torch.full((T * k,), -1, dtype=torch.int32, device=d)
    meta = torch.zeros((Lr, 4 + 4 * Z.ZC_ZMAX_CAP), dtype=torch.int32, device=d)
    rt = torch.zeros(1, dtype=torch.int64, device=d)
    PL = Z._peer_lib(L)
    rng = np.random.default_rng(3)
    bad = 0
    for it in range(400):
        rnd = int(rng.integers(0, 10_000))
        sel = int(rng.integers(0, 2))
        owner.numpy()[...] = rng.integers(0, 4, size=(2, Lr, R)).astype(np.int8)  # the host edits the board (CPU stores)
        if rng.random() < 0.8:
            ring.numpy()[rnd % Z.ZC_RING] = ((rnd + 1) << 1) | sel
        else:
            ring.numpy()[rnd % Z.ZC_RING] = ((rnd - 63) << 1) | sel  # an older round's entry: not announced
        layer, me = int(rng.integers(0, Lr)), int(rng.integers(2, 4))
        slots = rng.integers(-1, R + 2, size=(T, k)).astype(np.int32)
        cs = torch.from_numpy(slots).to(d)
        rt.fill_(rnd)
        rc = PL.formhp_zc_peer_split(cs.data_ptr(), T * k, R, layer, Lr, me, pr, rt.data_ptr(), po, ps, tabs[0][layer].data_ptr(),
                                     tabs[1][layer].data_ptr(), tabs[2][layer].data_ptr(), out.data_ptr(), meta[layer].data_ptr(),
                                     ctypes.c_void_p(torch.cuda.current_stream(d).cuda_stream))
        torch.cuda.synchronize(d)
        want = Z.peer_split_reference(ring.numpy(), owner.numpy(), rnd, layer, slots, me)
        got = out.view(T, k).cpu().numpy()
        rows = sorted(set(want[want >= 0].tolist()))
        sc_ok = all(np.array_equal(tabs[i][layer, rows].cpu().numpy(), scale.numpy()[i, layer, rows]) for i in range(3))
        if rc != 0 or not np.array_equal(got, want) or int(meta[layer, 2].item()) != int((want >= 0).sum()) or not sc_ok:
            bad += 1
    return bad == 0, f"400 launches, board edited by the host between them: {400 - bad} equal to the reference"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="0")
    ap.add_argument("--experts", type=int, default=48)
    ap.add_argument("--tokens", type=int, default=7)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--format", default="nvfp4", help="formhp-expfmt-1030: expert format of the CPU rows (nvfp4 | int4g128)")
    args = ap.parse_args()
    from flliper.srt import formhp_expert_format as _ef

    _ef.set_current(_ef.FORMATS[args.format])
    devs = [int(d) for d in args.devices.split(",") if d != ""]
    t_start = time.time()
    L = Z.lib()
    S = Z.sim_lib()
    g = torch.Generator().manual_seed(7)
    all_ok = True
    arenas = {}
    for form in ("torch", "mmap-portable", "mmap-mapped"):
        arenas[form] = HostArena(form, max(3, args.experts), g)
        a = arenas[form]
        reg = "" if a.mm is None else f" cudaHostRegister rc={a.register_error}"
        ptr = a.device_ptrs(L, 0)
        print(f"[host] {form}:{reg} device pointer {'ok' if ptr[0] else 'REFUSED'}")
    for dev in devs:
        name = torch.cuda.get_device_name(dev)
        for form, a in arenas.items():
            if a.device_ptrs(L, 0)[0] == 0:
                continue
            ok, txt = parity(L, S, dev, a, g)
            all_ok &= ok
            print(f"[parity] cuda:{dev} {name} {form}: {'PASS' if ok else 'FAIL'} {txt}")
    for dev in devs:  # formhp-zca16-1029 (Q1 MUSS 1): the shared exp on every card
        ok, txt = det_exp_parity(L, S, dev)
        all_ok &= ok
        print(f"[det-exp] cuda:{dev} {torch.cuda.get_device_name(dev)}: {'PASS' if ok else 'FAIL'} {txt}")
    for dev in devs:  # formhp-zc3-1027: the 3080s' split kernel
        ok, txt = peer_split_parity(L, dev, g)
        all_ok &= ok
        print(f"[peer-split] cuda:{dev} {torch.cuda.get_device_name(dev)}: {'PASS' if ok else 'FAIL'} {txt}")
    best_form = next((f for f in ("mmap-portable", "mmap-mapped", "torch") if arenas[f].device_ptrs(L, 0)[0]), "torch")
    res = {}
    for dev in devs:
        rate(L, dev, arenas[best_form], args.experts, args.tokens, args.reps, g, res, ("alone", dev))
        ms, gbps = res[("alone", dev)]
        print(f"[rate] alone cuda:{dev} {torch.cuda.get_device_name(dev)} {args.experts} experts x {args.tokens} tokens: "
              f"{ms:.2f} ms = {gbps:.1f} GB/s of expert bytes ({best_form})")
    if len(devs) > 1:
        ths = [threading.Thread(target=rate, args=(L, d, arenas[best_form], args.experts, args.tokens, args.reps, g, res,
                                                   ("together", d))) for d in devs]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        agg = 0.0
        for d in devs:
            ms, gbps = res[("together", d)]
            agg += gbps
            print(f"[rate] together cuda:{d}: {ms:.2f} ms = {gbps:.1f} GB/s")
        print(f"[rate] together aggregate {agg:.1f} GB/s over {len(devs)} cards (the shared uplink: the split's input)")
    for a in arenas.values():
        a.close()
    print(f"[done] {'PASS' if all_ok else 'FAIL'} in {time.time() - t_start:.1f} s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
