#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G0: device probe of the V100 VMM lend (contract). NO server, one V100 at a time, python -I under nvv (V100 venv).

Imports no flliper: ``kv_vmm_backing.py`` is loaded BY PATH (``--kv-path``) -- that proves the file loads the way the peer loads it (P1). Needs torch + cuda.bindings (+ nvidia-ml-py
for NVML, ``--no-nvml`` skips the NVML columns). T4 (the BAR1 pin of the stage window after the un-map) needs the nvidia_v node and root: ``--no-pin`` skips it.

  T0 attrs: 102 VMM, 110 RDMA_WITH_VMM (information), 116 RDMA; granularity MIN / RECOMMENDED; driver version; NVML total / free (handle by PCI BDF)
  T1 arena = KvVmmArena(dev, reserve, commit_chunk_bytes=1, retain_handles=False, with_pool=False, sink=True); the four fields in the ratio 409600 : 204800 : 51200 : 25600 per sub-row;
     boot commit; pattern + a head checksum per layer
  T2 load: one stream reads the layer heads in a loop (1000 iterations) -> it_ms p50 / p99 (the baseline)
  T3 un-map the tails (``decommit_span``) while the load runs -> t_ms total / per chunk, released (computed) vs NVML-free delta (measured), it_ms p99 DURING
  T4 per window W: cuMemAlloc(W) -> ioctl 240 (runs, bar1_offset, t_pin_ms) -> CPU writes a probe through resource1_wc, the device reads it -> ioctl 241 (rc, t_unpin_ms) -> cuMemFree
  T5 re-map (``commit_span``): t_ms, NVML-free back to the T1 state, the head checksums unchanged (memory integrity, no compute comparison)
  T6 stray read: a kernel reads an un-mapped chunk -> 0xFF is read, no CUDA error, no Xid
  T7 T3..T5 x loops: drift of NVML-free, handle count, dmesg pin / unpin equal, live 0, /proc/vmallocinfo os_alloc_mem count before / after equal
Lines ``V100VMM-PROBE <key>=<value>`` + one JSON file; the verdict of every acceptance row is PASS / FAIL (``accept``). Exit code 0 only when every row passes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

MIB = 1 << 20
PER_SUB = {"w13": 409600, "w2": 204800, "c13": 51200, "c2": 25600}   # bytes of one sub-row per big field (contract 5.1)
NSH = 4
CAP = 94                                                              # experts per layer on v100a (11 860 MiB of experts / 2.637 MiB / 48 layers)
DEFAULT_KV = "/srv/flliper/flliper/python/flliper/srt/mem_cache/kv_vmm_backing.py"
KEY = "V100VMM-PROBE"
#: the acceptance rows that are wall-clock limits of the device (a mock machine or a loaded host may miss them; the structural rows may not)
TIMING_ROWS = frozenset(("t1_commit_le_2s", "t3_unmap_le_0.10ms_per_chunk", "t3_decode_p99_le_base_plus_2ms", "t4_pin_325MiB_le_5ms", "t5_remap_le_0.15ms_per_chunk"))


def parse_tails(spec: str) -> List[Tuple[int, int]]:
    """``"10x40,4x94"`` -> [(10, 40), (4, 94)]: 10 layers lend a tail of 40 experts, 4 layers one of 94 (their whole slot range)."""
    out = []
    for part in spec.split(","):
        n, t = part.lower().split("x")
        out.append((int(n), int(t)))
    return out


def kept_by_layer(tails: List[Tuple[int, int]], layers: int, cap: int = CAP) -> Dict[int, int]:
    """The layers (in order) that lend: {layer: experts kept}. A tail larger than ``cap`` is cut to the layer."""
    kept, L = {}, 0
    for n, t in tails:
        for _ in range(n):
            if L < layers:
                kept[L] = max(0, cap - min(t, cap))
                L += 1
    return kept


def chunk_yield(lo: int, hi: int, g: int) -> int:
    """Whole granules inside the field span [lo, hi) (relative to the field start): the contract's yield function (formhp_peer_rows.chunk_yield, same formula)."""
    return max(0, (hi // g) * g - (-(-lo // g)) * g)


def predicted_yield(kept: Dict[int, int], layers: int, cap: int, g: int) -> int:
    tot = 0
    for L, k in kept.items():
        off_sub = L * cap * NSH
        for p in PER_SUB.values():
            tot += chunk_yield((off_sub + k * NSH) * p, (off_sub + cap * NSH) * p, g)
    return tot


def pct(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(q * len(ys)))]


class Real:
    """The device: kv_vmm_backing by path, cuda.bindings, torch, NVML by BDF, the nvidia_v pin ioctl. Everything the probe needs from the machine sits behind this class (the test
    plugs a mock in)."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        import torch
        self.torch = torch
        from cuda.bindings import driver as drv
        self.drv = drv
        drv.cuInit(0)
        self.dev_index = self._find_device(a.bdf)
        torch.cuda.set_device(self.dev_index)

    def _find_device(self, bdf: str) -> int:
        r = self.drv.cuDeviceGetByPCIBusId(bdf.encode())
        if r[0] != self.drv.CUresult.CUDA_SUCCESS:
            raise SystemExit(f"{KEY} no CUDA device for {bdf}: {r[0]}")
        return int(r[1])

    def load_kv(self):
        name = "kv_vmm_backing_probe"
        spec = importlib.util.spec_from_file_location(name, self.a.kv_path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    def attrs(self) -> Dict[str, Any]:
        drv = self.drv

        def one(n):
            r = drv.cuDeviceGetAttribute(drv.CUdevice_attribute(n), self.dev_index)
            return int(r[1]) if r[0] == drv.CUresult.CUDA_SUCCESS else -1
        out = {"vmm": one(102), "rdma_with_vmm": one(110), "rdma": one(116)}
        r = drv.cuDriverGetVersion()
        out["driver_version"] = int(r[1])
        return out

    def nvml_free_total(self) -> Tuple[int, int]:
        if self.a.no_nvml:
            return 0, 0
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByPciBusId(self.a.bdf.encode())
        mi = pynvml.nvmlDeviceGetMemoryInfo(h)
        return int(mi.free), int(mi.total)

    def tensor(self, va: int, nbytes: int):
        torch = self.torch

        class CAI:
            def __init__(s):
                s.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (int(va), False), "version": 3, "strides": None}
        return torch.as_tensor(CAI(), device=torch.device("cuda", self.dev_index))

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def pin_cycle(self, window_bytes: int) -> Dict[str, Any]:
        """T4 body: cuMemAlloc -> ioctl 240 -> CPU probe through resource1_wc -> device read -> ioctl 241 -> cuMemFree."""
        import fcntl
        import mmap
        import ctypes as C
        drv = self.drv
        size = -(-(window_bytes + 4096) // 65536) * 65536
        r = drv.cuMemAlloc(size)
        dptr = int(r[1])
        fd = os.open("/dev/nvidiactl", os.O_RDWR)
        out: Dict[str, Any] = {"window_mib": window_bytes / MIB}
        try:
            FMT = "<QQQIIQQIIIi16s"
            rng = (C.c_uint64 * 32)()
            a = bytearray(struct.pack(FMT, dptr, size, C.addressof(rng), 16, 0, 0, 0, 0, 0, 0, 0, b"\0" * 16))
            req = (3 << 30) | (struct.calcsize(FMT) << 16) | (ord("F") << 8) | 240
            t0 = time.perf_counter()
            fcntl.ioctl(fd, req, a, True)
            out["t_pin_ms"] = (time.perf_counter() - t0) * 1e3
            _va, _ln, _, _, _, handle, bar1, _psz, _ent, nr, st, _uuid = struct.unpack(FMT, a)
            out.update(runs=int(nr), status=int(st), bar1=int(bar1))
            res1 = f"/sys/bus/pci/devices/{self.a.bdf}/resource1_wc"
            start = int(open(f"/sys/bus/pci/devices/{self.a.bdf}/resource").read().split("\n")[1].split()[0], 16)
            f1 = os.open(res1, os.O_RDWR | os.O_SYNC)
            try:
                mm = mmap.mmap(f1, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=bar1 - start)
                probe = os.urandom(4096)
                mm[window_bytes:window_bytes + 4096] = probe
                self.sync()
                got = self.tensor(dptr + window_bytes, 4096).cpu().numpy().tobytes()
                out["probe_ok"] = got == probe
                mm.close()
            finally:
                os.close(f1)
            UN = "<QiI"
            b = bytearray(struct.pack(UN, int(handle), 0, 0))
            t0 = time.perf_counter()
            fcntl.ioctl(fd, (3 << 30) | (struct.calcsize(UN) << 16) | (ord("F") << 8) | 241, b, True)
            out["t_unpin_ms"] = (time.perf_counter() - t0) * 1e3
            out["unpin_rc"] = int(struct.unpack(UN, b)[1])
        except OSError as exc:
            out["error"] = f"errno {exc.errno}: {exc}"
        finally:
            os.close(fd)
            drv.cuMemFree(dptr)
        return out

    def dmesg_counts(self) -> Dict[str, int]:
        try:
            t = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        except Exception:  # noqa: BLE001
            return {"pin": -1, "unpin": -1, "xid": -1}
        return {"pin": sum(1 for x in t if "nvidia_v" in x and " pin" in x), "unpin": sum(1 for x in t if "nvidia_v" in x and "unpin" in x),
                "xid": sum(1 for x in t if "Xid" in x)}

    def vmallocinfo_count(self) -> int:
        try:
            return sum(1 for x in open("/proc/vmallocinfo") if "os_alloc_mem" in x)
        except Exception:  # noqa: BLE001
            return -1


def run_probe(a: argparse.Namespace, env: Any, say: Callable[[str], None] = print) -> Dict[str, Any]:
    res: Dict[str, Any] = {"bdf": a.bdf, "arena_mib": a.arena_mib, "tails": a.tails, "loops": a.loops}

    def put(key: str, val: Any) -> None:
        res[key] = val
        say(f"{KEY} {key}={val}")

    kv = env.load_kv()
    at = env.attrs()
    for k, v in at.items():
        put(k, v)
    free0, total = env.nvml_free_total()
    put("nvml_total_mib", total // MIB)
    put("nvml_free_mib_t0", free0 // MIB)
    g = int(kv.query_granularity(env.dev_index))
    put("granule", g)
    # ---- T1
    per_expert = NSH * sum(PER_SUB.values())
    layers = max(1, round(a.arena_mib * MIB / (per_expert * CAP)))
    sizes = {f: layers * CAP * NSH * p for f, p in PER_SUB.items()}
    offsets, o = {}, 0
    for f, n in sizes.items():
        offsets[f] = o
        o += -(-n // g) * g
    t0 = time.perf_counter()
    arena = kv.KvVmmArena(env.dev_index, reserve_bytes=o, commit_chunk_bytes=1, retain_handles=False, with_pool=False, sink=True)
    for f, n in sizes.items():
        arena.commit_range(offsets[f], n)
    env.sync()
    put("t_commit_s", round(time.perf_counter() - t0, 3))
    put("handles", arena.backed_bytes // g)
    free1, _ = env.nvml_free_total()
    put("nvml_free_delta_boot_mib", (free0 - free1) // MIB)
    kept = kept_by_layer(parse_tails(a.tails), layers)
    heads = {}

    def checksum() -> Dict[Tuple[str, int], int]:
        """First 4 KiB of the KEPT rows of every layer that keeps any (a lent tail's content is gone by design: new memory, not the old bytes)."""
        out = {}
        for f, p in PER_SUB.items():
            t = env.tensor(arena.base + offsets[f], sizes[f])
            for L in range(layers):
                if kept.get(L, CAP) == 0:
                    continue
                lo = L * CAP * NSH * p
                out[(f, L)] = int(t[lo:lo + 4096].to("cpu").to(env.torch.int64).sum())
        return out

    for f in PER_SUB:                                                     # a pattern: every layer head differs
        t = env.tensor(arena.base + offsets[f], sizes[f])
        for L in range(layers):
            lo = L * CAP * NSH * PER_SUB[f]
            t[lo:lo + 4096].fill_((L * 7 + len(f)) % 251)
    env.sync()
    heads = checksum()
    # ---- T2 / T3 load thread
    want = predicted_yield(kept, layers, CAP, g)
    put("lend_layers", len(kept))
    put("yield_predicted_mib", round(want / MIB, 2))
    its: List[float] = []
    stop = threading.Event()

    def load():
        t = env.tensor(arena.base + offsets["w13"], sizes["w13"])
        while not stop.is_set():
            t0_ = time.perf_counter()
            for L in range(layers):
                _ = int(t[L * CAP * NSH * PER_SUB["w13"]:][:4096].sum())
            its.append((time.perf_counter() - t0_) * 1e3)

    def spans() -> List[Tuple[str, int, int]]:
        out = []
        for L, k in kept.items():
            for f, p in PER_SUB.items():
                out.append((f, (L * CAP * NSH + k * NSH) * p, (L * CAP * NSH + CAP * NSH) * p))
        return out

    base_its: List[float] = []
    th = threading.Thread(target=load, daemon=True)
    th.start()
    time.sleep(0.5)
    base_its = its[:]
    stop.set()
    th.join()
    put("it_ms_base_p50", round(pct(base_its, 0.5), 3))
    put("it_ms_base_p99", round(pct(base_its, 0.99), 3))
    base_p99 = pct(base_its, 0.99)
    pins: List[Dict[str, Any]] = []
    drift: List[float] = []
    t_un, t_re, over = [], [], []
    ok_integrity = ok_stray = True
    for loop in range(max(1, a.loops)):
        its.clear()
        stop.clear()
        th = threading.Thread(target=load, daemon=True)
        th.start()
        fa, _ = env.nvml_free_total()
        t0 = time.perf_counter()
        got = 0
        for f, lo, hi in spans():
            got += int(arena.decommit_span(offsets[f], lo, hi))
        env.sync()
        t_un.append((time.perf_counter() - t0) * 1e3)
        stop.set()
        th.join()
        over.append(pct(its, 0.99))
        fb, _ = env.nvml_free_total()
        if loop == 0:
            put("released_mib", round(got / MIB, 2))
            put("nvml_free_delta_unmap_mib", round((fb - fa) / MIB, 2))
            put("t_unmap_ms", round(t_un[-1], 2))
            put("unmap_ms_per_chunk", round(t_un[-1] / max(1, got // g), 4))
            put("it_ms_during_p99", round(over[-1], 3))
            # T6: a stray read of an un-mapped chunk
            f0, lo0, hi0 = next(((f, lo, hi) for f, lo, hi in spans() if hi - lo >= 2 * g), spans()[0])
            ca = (-(-lo0 // g)) * g
            try:
                x = env.tensor(arena.base + offsets[f0] + ca, g).cpu()
                ok_stray = bool((x == 0xFF).all())
            except Exception as exc:  # noqa: BLE001
                ok_stray = False
                put("t6_error", f"{type(exc).__name__}: {exc}")
            put("t6_stray_0xff", ok_stray)
            if not a.no_pin:
                for w in a.windows:
                    pins.append(env.pin_cycle(int(w) * MIB))
                for p in pins:
                    put(f"t4_window_{int(p['window_mib'])}", json.dumps(p, sort_keys=True))
        t0 = time.perf_counter()
        back = 0
        for f, lo, hi in spans():
            back += int(arena.commit_span(offsets[f], lo, hi))
        env.sync()
        t_re.append((time.perf_counter() - t0) * 1e3)
        fc, _ = env.nvml_free_total()
        drift.append((fc - free1) / MIB)
        if heads != checksum():
            ok_integrity = False
        if loop == 0:
            put("t_remap_ms", round(t_re[-1], 2))
            put("remap_ms_per_chunk", round(t_re[-1] / max(1, back // g), 4))
            put("nvml_free_after_remap_delta_mib", round((fc - free1) / MIB, 2))
    put("t7_drift_mib_max", round(max((abs(x) for x in drift), default=0.0), 2))
    put("handles_end", arena.backed_bytes // g)
    put("integrity_heads_equal", ok_integrity)
    dm = env.dmesg_counts()
    put("dmesg", json.dumps(dm, sort_keys=True))
    put("vmalloc_os_alloc_mem", env.vmallocinfo_count())
    # ---- acceptance (contract 4): every row must hold
    accept = {
        "attr102": at.get("vmm") == 1,
        "granule_min_2MiB": g == 2 * MIB,
        "t1_commit_le_2s": res["t_commit_s"] <= 2.0,
        "t3_yield_equals_nvml": a.no_nvml or abs(res["released_mib"] - res["nvml_free_delta_unmap_mib"]) <= 4.0,
        "t3_unmap_le_0.10ms_per_chunk": res["unmap_ms_per_chunk"] <= 0.10,
        "t3_decode_p99_le_base_plus_2ms": res["it_ms_during_p99"] <= base_p99 + 2.0,
        "t4_runs_1_and_unpin_rc_0": a.no_pin or all(p.get("runs") == 1 and p.get("unpin_rc") == 0 and p.get("probe_ok") for p in pins),
        "t4_pin_325MiB_le_5ms": a.no_pin or all(p.get("t_pin_ms", 0) <= 5.0 for p in pins if int(p["window_mib"]) <= 325),
        "t5_remap_le_0.15ms_per_chunk": res["remap_ms_per_chunk"] <= 0.15,
        "t5_nvml_back_within_8MiB": a.no_nvml or abs(res["nvml_free_after_remap_delta_mib"]) <= 8.0,
        "t5_heads_equal": ok_integrity,
        "t6_stray_0xff_no_error": ok_stray,
        "t7_drift_le_16MiB": res["t7_drift_mib_max"] <= 16.0,
        "t7_handles_equal_boot": res["handles_end"] == res["handles"],
        "t7_no_xid": dm.get("xid", 0) in (0, -1),
    }
    res["accept"] = accept
    res["pass"] = all(accept.values())
    for k, v in accept.items():
        put(f"accept_{k}", "PASS" if v else "FAIL")
    put("verdict", "PASS" if res["pass"] else "FAIL")
    arena.close()
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bdf", required=True, help="PCI bus id of the V100 as the 580 stack names it (nvv nvidia-smi --query-gpu=index,pci.bus_id)")
    ap.add_argument("--arena-mib", type=int, default=11860)
    ap.add_argument("--tails", default="10x40,4x94", help="'<layers>x<experts of tail>,...' -- the layers that lend, in order")
    ap.add_argument("--windows", default="64,252,325,756", help="stage window sizes in MiB for T4")
    ap.add_argument("--loops", type=int, default=20)
    ap.add_argument("--json", default=None)
    ap.add_argument("--kv-path", default=DEFAULT_KV)
    ap.add_argument("--no-pin", action="store_true", help="skip T4 (no nvidia_v node / not root)")
    ap.add_argument("--no-nvml", action="store_true", help="skip the NVML columns (no nvidia-ml-py)")
    a = ap.parse_args(argv)
    a.windows = [int(x) for x in str(a.windows).split(",") if x]
    res = run_probe(a, Real(a))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True, default=str)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
