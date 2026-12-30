#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""D2D micro-bench over barlink BAR1 between the Form B cards (formhp-d2d-1029): latency and bandwidth per card pair and direction, the
way Form B moves bytes -- as KERNEL STORES into the peer's mapped BAR, as COPY ENGINE writes, as READS (what the swap UP does today), and as
a FLAG ping-pong (what every MoE layer of a decode window does). Each arm sits beside the host-RAM route of the same bytes and beside the
PCIe physics of the path.

A D2D value under 70 % of the path's PCIe ceiling (bandwidth arms, sizes >= 2.64 MiB) is
marked UNTER70 -- "falsch implementiert, bis erklaert" --, and a D2D arm slower than its host route is marked LANGSAMER_ALS_HOST.

    PYTHONPATH=<worktree>/python python3 scripts/formhp/formhp_d2d_bench.py [--out d2d.json] [--timeout-s 600] [--dry-run] [--force]

NEEDS: a gpuq window on all three cards, the NF server STOPPED (the parent refuses when NVML lists a compute process on one of the cards,
unless ``--force``), and what every barlink BAR1 region needs (/dev/dmabuf_holder, the reg key, writable ``resource1_wc``; on the host,
or a container with those bind-mounted RW and SYS_ADMIN -- same as scripts/formhp/formhp_transport_probe.py). It books nothing.

Cards are resolved by NVML NAME and PCI bus id, never by index: rank 0 = the RTX 5090, ranks 1 / 2 = the RTX 3080s in PCI bus order.
One child process per card (``CUDA_VISIBLE_DEVICES`` = all three UUIDs, ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, gloo group).

Regions (the PRODUCTION opener ``barlink_user_region.open_directed_region``: VMM allocation, dma-buf export, attach + BAR1 mmap +
``cudaHostRegister(IoMemory)`` on the writer, byte check), each opened on its own so one failing direction does not hide the others:
  down  owners 3080A/B, edges 5090->3080A, 5090->3080B      (Form B: peer request, swap DOWN)
  up    owner 5090 (one slice per writer), edges 3080A/B->5090   (Form B: peer partial push; the swap UP push that does not exist yet)
  p2p   owners 3080A/B, edges 3080A<->3080B                 (no Form B path today)
A rank that writes an edge also holds the mapping to READ the destination's region: ``read`` arms are that mapping read by the writer
(data flowing dst -> src), e.g. the 5090 reading a 3080 slot = today's swap UP.

Arms per edge and size (64 B, 4 KiB, 64 KiB, 2.64 MiB = one expert, 64 MiB), CUDA-event timed on the acting card, median over >= --reps:
  ce_write   cudaMemcpyAsync local VRAM -> the peer's BAR mapping (= region.put), then the 4-B read-back fence (= region.fence: a non-posted
             read on the same path that cannot pass the posted writes) -- the time to LANDED bytes, not to posted ones
  ce_write_posted  the same without the fence (what a copy-engine event alone reports)
  sm_write   an elementwise kernel (16-B vector stores, full grid) storing into the mapping, then the fence
  ce_read    cudaMemcpyAsync from the mapping into local VRAM (non-posted reads by the copy engine)
  sm_read    an elementwise kernel loading from the mapping (many reads in flight)
  host       the host-RAM route of the same bytes: D2H into pinned RAM on the source + H2D on the destination, each event-timed, summed
Ping-pong per card pair (5090<->3080A, 5090<->3080B, 3080A<->3080B), payload 64 B / 4 KiB / 64 KiB: one persistent Triton program per
card; the initiator stores the payload into the peer's region, a release.sys flag behind it, and spins (acquire.sys loads on its OWN VRAM)
for the answer; the responder spins, checks the payload's last word against the round (order violation = a flag that overtook its
payload), answers the same way. %globaltimer on the initiator -> half round trip. Deadline per wait (no hang).
Concurrency arms (CE, 64 MiB): 5090 -> both 3080s at once (shared 5090 link), both 3080s -> 5090 at once, 5090 <-> 3080A both ways.

Physics: per card the PCIe link from sysfs (current speed / width) and, where readable, MaxPayload / MaxReadReq (lspci -vvv); ceiling of a
path = the slowest link on it, raw = GT/s x width x 128/130 / 8, posted-write payload rate = raw x MPS / (MPS + 24). Printed per arm: pct of
the ceiling and the verdict.

Output: one ``D2DBENCH {json}`` line per rank, then the parent's table and ``--out`` JSON.

Fremdprojekte: scripts/p2p_readiness/d2d_bench.py (in-repo, size ladder + host arm; it used cudaMemcpyPeer, which has no P2P on these
GeForce cards) and scripts/formhp/formhp_transport_probe.py (in-repo, the spawn / gloo / region pattern) -- adopted; nvbandwidth (NVIDIA,
Apache-2.0) measures CE and SM copies between peers the same way but only over CUDA peer access (cudaDeviceCanAccessPeer is False on this
rig, formb-gpu-window-1025 item 5), so it cannot see the barlink mapping; p2pBandwidthLatencyTest (cuda-samples, BSD-3) likewise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

MARKER = "D2DBENCH "
SIZES = (64, 4096, 65536, 2_768_240, 64 << 20)
PP_SIZES = (64, 4096, 65536)
BW_MIN_BYTES = 2_768_240  # bandwidth verdicts only from one expert up (small sizes are latency)
SLOT = (64 << 20) + (1 << 20)  # one writer's slice in a region: the largest size + room for the ping-pong words
PP_FLAG_OFF = 0  # inside a slice: the ping-pong flag word ...
PP_PAY_OFF = 4096  # ... and its payload
DATA_OFF = 1 << 20  # inside a slice: the bulk arms' target
TLP_OVERHEAD = 24  # bytes of TLP header + framing + DLLP share per posted-write TLP (12-16 B header, 2 B seq, 4 B LCRC, 2 B framing, DLLP)
UNTER70 = 0.70

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- the parent and the CPU test of the physics need no Triton
    _HAS_TRITON = False


# ------------------------------------------------------------------------------------------------ physics (parent, CPU-testable)
def link_rate_gbs(gts: float, width: int) -> float:
    """Raw PCIe rate per direction in GB/s: GT/s x lanes x encoding / 8 (128b/130b from Gen3 on, 8b/10b below)."""
    enc = 128.0 / 130.0 if gts >= 8.0 else 0.8
    return gts * width * enc / 8.0


def posted_rate_gbs(raw_gbs: float, mps: int) -> float:
    """Payload rate of posted writes with ``mps``-byte TLPs."""
    return raw_gbs * mps / (mps + TLP_OVERHEAD)


def parse_speed(s: str) -> float:
    m = re.search(r"([\d.]+)\s*GT/s", s or "")
    return float(m.group(1)) if m else 0.0


def _read_link(p: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
        try:
            out[k] = open(os.path.join(p, k)).read().strip()
        except OSError:
            out[k] = ""
    return out


def _width(v: str) -> int:
    try:
        return int(v)
    except ValueError:
        return 0


def sysfs_link(bdf: str, root: str = "/sys/bus/pci/devices") -> Dict[str, Any]:
    """The card's link. ``gts`` / ``width`` = what the link TRAINS to under load: min(the card's max, its upstream bridge port's max).
    The CURRENT values are kept for the log only -- read idle they show the power-saving state (formhp-d2d-1029, 12:32 run: 2.5 GT/s
    with ASPM, the card clocked down -> a false 3.66 GB/s ceiling); ``load_link`` reads them again under load."""
    p = os.path.join(root, bdf.lower())
    out: Dict[str, Any] = {"bdf": bdf}
    out.update(_read_link(p))
    gts, width = parse_speed(out["max_link_speed"]), _width(out["max_link_width"])
    up = ""
    try:
        up = os.path.dirname(os.path.realpath(p))  # the upstream bridge (switch downstream port / root port) of the card
        bl = _read_link(up)
        bg, bw = parse_speed(bl["max_link_speed"]), _width(bl["max_link_width"])
        out["bridge"] = os.path.basename(up)
        out["bridge_max_link_speed"], out["bridge_max_link_width"] = bl["max_link_speed"], bl["max_link_width"]
        if bg:
            gts = min(gts, bg) if gts else bg
        if bw:
            width = min(width, bw) if width else bw
    except OSError:
        pass
    out["gts"], out["width"] = gts, width
    out["idle_gts"], out["idle_width"] = parse_speed(out["current_link_speed"]), _width(out["current_link_width"])
    return out


def load_link(bdf: str, root: str = "/sys/bus/pci/devices") -> str:
    """The card's CURRENT link, read right after a bulk arm (under load): 'GT/s xW'."""
    l = _read_link(os.path.join(root, bdf.lower()))
    return f"{parse_speed(l['current_link_speed'])} GT/s x{_width(l['current_link_width'])}"


def parse_devctl(text: str) -> Tuple[Optional[int], Optional[int]]:
    """MaxPayload / MaxReadReq of the DevCtl block of ``lspci -vvv`` (None when the capabilities are not readable)."""
    i = text.find("DevCtl:")
    block = text[i:] if i >= 0 else ""
    mp = re.search(r"MaxPayload (\d+) bytes", block)
    mr = re.search(r"MaxReadReq (\d+) bytes", block)
    return (int(mp.group(1)) if mp else None, int(mr.group(1)) if mr else None)


def lspci_devctl(bdf: str) -> Tuple[Optional[int], Optional[int]]:
    try:
        out = subprocess.run(["lspci", "-vvv", "-s", bdf], capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return None, None
    return parse_devctl(out)


def order_state(bdf: str) -> Dict[str, Any]:
    """formhp-d2d-1029 (Q1 MUSS 2): the card's PCIe Device Control word and its Relaxed Ordering / No Snoop bits (config space, else lspci;
    None = not readable here -- then the result holds for an UNKNOWN RO state). WRITES_ORDERING is per CUDA device: the ranks report it
    (``order_facts`` of every rank record)."""
    try:
        from flliper.srt.layers.moe.formhp_peer_order import DEVCTL_NOSNOOP, pci_devctl

        word, ro, src = pci_devctl(bdf)
        return {"devctl": None if word is None else hex(word), "ro": ro, "nosnoop": None if word is None else int(bool(word & DEVCTL_NOSNOOP)),
                "devctl_src": src}
    except Exception as e:  # noqa: BLE001
        return {"devctl": None, "ro": None, "nosnoop": None, "devctl_src": f"error {type(e).__name__}: {e}"}


def path_ceiling(links: Sequence[Dict[str, Any]], mps: Optional[int]) -> Dict[str, Any]:
    """Ceiling of a path through ``links`` (the endpoints; the switch ports of this rig are all Gen4 x16, printed separately)."""
    raws = [link_rate_gbs(l["gts"], l["width"]) for l in links if l.get("gts") and l.get("width")]
    if not raws:
        return {"raw_gbs": None, "posted_gbs": None, "mps": mps}
    raw = min(raws)
    m = mps or 256
    return {"raw_gbs": round(raw, 2), "posted_gbs": round(posted_rate_gbs(raw, m), 2), "mps": mps, "mps_assumed": mps is None}


def verdict(gbs: Optional[float], ceiling: Optional[float], nbytes: int, host_gbs: Optional[float] = None) -> str:
    marks = []
    if gbs is not None and ceiling and nbytes >= BW_MIN_BYTES and gbs < UNTER70 * ceiling:
        marks.append("UNTER70")
    if gbs is not None and host_gbs is not None and gbs < host_gbs:
        marks.append("LANGSAMER_ALS_HOST")
    return ",".join(marks) or "ok"


def resolve_cards(rows: Sequence[Tuple[int, str, str, str]]) -> List[Tuple[int, str, str, str]]:
    """``rows`` = (nvml index, uuid, name, pci bus id) -> [5090, 3080 (lower bus), 3080 (higher bus)]; refuses any other inventory."""
    big = [r for r in rows if "5090" in r[2]]
    small = sorted((r for r in rows if "3080" in r[2]), key=lambda r: r[3].lower())
    if len(big) != 1 or len(small) != 2:
        raise SystemExit(f"need exactly one RTX 5090 and two RTX 3080 (NVML: {[(r[0], r[2], r[3]) for r in rows]})")
    return [big[0], small[0], small[1]]


def norm_bdf(bus: str) -> str:
    """NVML '00000000:15:00.0' -> sysfs '0000:15:00.0'."""
    b = bus.strip().lower()
    dom, rest = b.split(":", 1)
    return f"{int(dom, 16):04x}:{rest}"


# ------------------------------------------------------------------------------------------------ the ping-pong kernel
if _HAS_TRITON:

    @triton.jit
    def _st_release_sys(ptr, val):
        # the production flag store (formhp_st_release_sys_u32): a plain st.release.sys -- NOT an atomic, which a BAR1 / IoMemory mapping
        # need not support over PCIe; every thread stores the same word (the bar.sync before it orders the block's payload stores)
        tl.inline_asm_elementwise("st.release.sys.global.b32 [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,r", [ptr, val], dtype=tl.int32,
                                  is_pure=False, pack=1)

    @triton.jit
    def _pp_kernel(own_flag, peer_flag, own_pay, peer_pay, out, n_i32, iters, timeout_ns, first_timeout_ns, INITIATOR: tl.constexpr,
                   BLOCK: tl.constexpr):
        # one program; out = [ns of rounds 2..iters, errors (timeouts), order violations, rounds done, ns of round 1 (start skew)]
        # formhp-d2d-1029 (a run 5090->3080B with 64 B: rounds 0, tmo 1; the responder: viol 1999, tmo 0): round 1 also waits for the
        # OTHER card's kernel to start -- that rank's first launch of this variant (JIT / module load) came > 0.5 s after the initiator's,
        # the initiator timed out and then stored flags 2..2000 without waiting, the responder raced through them. Now: round 1 has its
        # own deadline (start skew), it is timed apart, and a side that timed out stores nothing more.
        offs = tl.arange(0, BLOCK)
        err = tl.zeros([], tl.int32)
        viol = tl.zeros([], tl.int32)
        done = tl.zeros([], tl.int32)
        t_start = tl.extra.cuda.globaltimer().to(tl.int64)
        t_r1 = t_start
        for i in range(1, iters + 1):
            word = tl.zeros([BLOCK], tl.int32) + i
            live = err == 0
            if INITIATOR:
                for b in range(0, n_i32, BLOCK):
                    tl.store(peer_pay + b + offs, word, mask=((b + offs) < n_i32) & live)
                tl.debug_barrier()
                _st_release_sys(peer_flag, tl.where(live, i, 0))  # after a timeout: 0 (no waiter may pass on it)
            lim = tl.where(i > 1, timeout_ns, first_timeout_ns)
            t0 = tl.extra.cuda.globaltimer().to(tl.int64)
            v = tl.atomic_add(own_flag, 0, sem="acquire", scope="sys")
            while (v < i) & (err == 0):
                v = tl.atomic_add(own_flag, 0, sem="acquire", scope="sys")
                err = err | ((tl.extra.cuda.globaltimer().to(tl.int64) - t0) > lim).to(tl.int32)
            ok = err == 0
            last = tl.load(own_pay + n_i32 - 1, volatile=True)
            viol += ((last != i) & ok).to(tl.int32)
            done += ok.to(tl.int32)
            if not INITIATOR:
                for b in range(0, n_i32, BLOCK):
                    tl.store(peer_pay + b + offs, word, mask=((b + offs) < n_i32) & ok)
                tl.debug_barrier()
                _st_release_sys(peer_flag, tl.where(ok, i, 0))
            t_r1 = tl.where(i == 1, tl.extra.cuda.globaltimer().to(tl.int64), t_r1)
        t_end = tl.extra.cuda.globaltimer().to(tl.int64)
        tl.store(out + 0, t_end - t_r1)
        tl.store(out + 1, err.to(tl.int64))
        tl.store(out + 2, viol.to(tl.int64))
        tl.store(out + 3, done.to(tl.int64))
        tl.store(out + 4, t_r1 - t_start)


def launch_pingpong(own_flag, peer_flag, own_pay, peer_pay, out, n_i32: int, iters: int, timeout_ns: int, initiator: bool,
                    block: int = 1024, first_timeout_ns: int = int(20e9)) -> None:
    """One persistent program (int32 views; ``out`` int64[5]). ``first_timeout_ns`` bounds round 1 (it also waits for the other card's
    kernel to start); ``timeout_ns`` every later round."""
    _pp_kernel[(1,)](own_flag, peer_flag, own_pay, peer_pay, out, int(n_i32), int(iters), int(timeout_ns), int(first_timeout_ns),
                     INITIATOR=bool(initiator), BLOCK=int(block), num_warps=4)


def pp_half_rtt_us(rounds_ns: int, done: int) -> Optional[float]:
    """Half round trip from the timed rounds 2..done (round 1 carries the start skew of the two kernels)."""
    return round(rounds_ns / (done - 1) / 2e3, 2) if done > 1 else None


# ------------------------------------------------------------------------------------------------ parent
def nvml_rows() -> List[Tuple[int, str, str, str]]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=30)
    if out.returncode != 0:
        raise SystemExit(f"nvidia-smi failed: {out.stderr.strip()[:300]}")
    rows = []
    for l in out.stdout.splitlines():
        if l.strip():
            p = [x.strip() for x in l.split(",")]
            rows.append((int(p[0]), p[1], p[2], p[3]))
    return rows


def busy_cards(uuids: Sequence[str]) -> List[str]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30).stdout
    return [l.strip() for l in out.splitlines() if l.strip() and l.split(",")[0].strip() in uuids]


def physics(cards) -> Dict[str, Any]:
    names = ["5090", "3080A", "3080B"]
    per = {}
    for nm, c in zip(names, cards):
        link = sysfs_link(norm_bdf(c[3]))
        mps, mrrs = lspci_devctl(norm_bdf(c[3]))
        link.update(mps=mps, mrrs=mrrs, raw_gbs=round(link_rate_gbs(link["gts"], link["width"]), 2) if link["gts"] else None)
        link.update(order_state(norm_bdf(c[3])))
        per[nm] = link
    mps = [per[n]["mps"] for n in names if per[n]["mps"]]
    m = min(mps) if mps else None
    paths = {}
    for a in range(3):
        for b in range(3):
            if a != b:
                paths[f"{names[a]}->{names[b]}"] = path_ceiling([per[names[a]], per[names[b]]], m)
    return {"cards": per, "paths": paths}


def barlink_preconditions() -> Dict[str, str]:
    """What open_directed_region needs in THIS process environment, checked before any child starts (formhp-d2d-1029: the 12:32 run had no
    driver tree mounted -> 'dma-buf export not possible' on every rank, every D2D arm 'region missing'): the dmabuf_holder device node and
    the open-kernel-module headers the dma-buf export fallback compiles against (barlink_bar1_ext.nv_include_paths)."""
    out: Dict[str, str] = {}
    out["/dev/dmabuf_holder"] = "ok" if os.path.exists("/dev/dmabuf_holder") else "FEHLT (--device /dev/dmabuf_holder)"
    try:
        from flliper.srt.distributed.device_communicators import barlink_bar1_ext as ext

        root = os.environ.get("FLLIPER_BARLINK_BAR1_NV_SOURCE", ext.NV_SOURCE_DEFAULT)
        out["nv_source"] = (f"ok {root}" if ext.nv_include_paths() is not None
                            else f"FEHLT {root} (mount the driver tree, e.g. -v .../nvidia-open-595:/opt/nvidia-open-595:ro)")
    except Exception as e:  # noqa: BLE001
        out["nv_source"] = f"FEHLT (import: {type(e).__name__}: {e})"
    return out


def parent(args) -> int:
    import socket

    rows = nvml_rows()
    cards = resolve_cards(rows)
    uuids = [c[1] for c in cards]
    phys = physics(cards)
    print("D2D-BENCH cards (resolved by NVML name + PCI bus): " + "; ".join(
        f"rank {i} = {c[2]} nvml {c[0]} bus {c[3]}" for i, c in enumerate(cards)))
    for n, l in phys["cards"].items():
        print(f"  {n}: trains to {l['gts']} GT/s x{l['width']} = raw {l['raw_gbs']} GB/s (card max {l['max_link_speed']} x{l['max_link_width']}, "
              f"bridge {l.get('bridge', '?')} max {l.get('bridge_max_link_speed', '?')} x{l.get('bridge_max_link_width', '?')}; idle now "
              f"{l['current_link_speed']} x{l['current_link_width']}) MPS {l['mps'] or '?'} MRRS {l['mrrs'] or '?'} "
              f"DevCtl {l.get('devctl') or '?'} RO {'?' if l.get('ro') is None else l['ro']} ({l.get('devctl_src', '?')})")
    for p, c in phys["paths"].items():
        print(f"  ceiling {p}: raw {c['raw_gbs']} GB/s, posted payload {c['posted_gbs']} GB/s (MPS {c['mps'] or '256 assumed'}), "
              f"70 % = {round(UNTER70 * c['posted_gbs'], 2) if c['posted_gbs'] else '?'} GB/s")
    pre = barlink_preconditions()
    print("BARLINK preconditions: " + "; ".join(f"{k} {v}" for k, v in pre.items()))
    missing = [k for k, v in pre.items() if v.startswith("FEHLT")]
    if missing:
        print(f"REFUSED: barlink cannot open a region here ({missing}) -- the 12:32 run measured only the host route for this reason")
        return 5
    if args.dry_run:
        return 0
    busy = busy_cards(uuids)
    if busy and not args.force:
        print("REFUSED: compute processes on the bench cards (stop the server first; --force overrides):\n  " + "\n  ".join(busy))
        return 2
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID", MASTER_ADDR="127.0.0.1",
               MASTER_PORT=str(port), PYTHONUNBUFFERED="1")
    env.pop("TRITON_INTERPRET", None)
    here = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(here, "..", "..", "python"), env.get("PYTHONPATH", "")])
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--rank", str(r), "--uuids", ",".join(uuids),
                               "--bdfs", ",".join(norm_bdf(c[3]) for c in cards),
                               "--timeout-s", str(int(args.timeout_s * 0.9)), "--reps", str(args.reps), "--pp-iters", str(args.pp_iters)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in range(3)]
    deadline = time.time() + args.timeout_s
    reports = []
    for r, p in enumerate(procs):
        try:
            out, err = p.communicate(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()  # our own child only
            out, err = p.communicate()
            err += f"\nHARD TIMEOUT after {args.timeout_s}s"
        line = [l for l in out.splitlines() if l.startswith(MARKER)]
        rep = json.loads(line[-1][len(MARKER):]) if line else {"rank": r, "failed": (err or "no output")[-1500:]}
        if p.returncode not in (0, None) and "failed" not in rep:
            rep["failed"] = f"exit {p.returncode}: {(err or '')[-800:]}"
        reports.append(rep)
    rowsout = table(reports, phys)
    summary = {"cards": [{"rank": i, "nvml": c[0], "uuid": c[1], "name": c[2], "bus": c[3]} for i, c in enumerate(cards)],
               "physics": phys, "ranks": reports, "table": rowsout}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"written {args.out}")
    bad = [r for r in reports if r.get("failed")]
    noreg = sorted({k for r in reports for k, v in (r.get("regions") or {}).items() if v != "ok"})
    if noreg:
        print(f"KEINE D2D-ZAHLEN fuer die Region(en) {noreg}: sie haben nicht geoeffnet (Gruende oben unter REGION) -- Lauf ungueltig")
    return 1 if (bad or noreg) else 0


NAMES = ("5090", "3080A", "3080B")


def table(reports: Sequence[Dict[str, Any]], phys: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Merge the ranks' rows, add pct of the path ceiling and the verdicts; print one line per row."""
    rows: List[Dict[str, Any]] = []
    for rep in reports:
        if rep.get("failed"):
            print(f"RANK {rep.get('rank')} FAILED: {rep['failed']}")
        for k, v in (rep.get("regions") or {}).items():
            if v != "ok":
                print(f"REGION {k} (rank {rep.get('rank')}): {v}")
        rows.extend(rep.get("rows", []))
    for r in rows:
        if r["arm"] == "_link":
            print(f"LINK UNDER LOAD after {NAMES[r['src']]}->{NAMES[r['dst']]} 64 MiB: " + ", ".join(f"{k} {v}" for k, v in r["load"].items()))
    for r in rows:
        if r["arm"] == "_pp_responder":
            print(f"   pp responder {NAMES[r['src']]}->{NAMES[r['dst']]} {r['bytes']} B: rounds {r.get('rounds_done')} tmo {r['timeouts']} "
                  f"viol {r['order_violations']} round1 {r.get('round1_us')} us")
    rows = [r for r in join_host_legs(rows) if not r["arm"].startswith("_pp") and r["arm"] != "_link"]
    host = {(r["src"], r["dst"], r["bytes"]): r.get("gbs") for r in rows if r["arm"] == "host"}
    for r in rows:
        known = 0 <= r["src"] < 3 and 0 <= r["dst"] < 3 and r["src"] != r["dst"]
        ceil = (phys["paths"].get(f"{NAMES[r['src']]}->{NAMES[r['dst']]}") or {}).get("posted_gbs") if known else None
        r["ceiling_gbs"] = ceil
        r["pct"] = round(100.0 * r["gbs"] / ceil, 1) if r.get("gbs") and ceil else None
        hg = host.get((r["src"], r["dst"], r["bytes"])) if (r["arm"] not in ("host", "pingpong") and r["src"] >= 0) else None
        if r.get("note", "").startswith("FAILED"):
            r["verdict"] = "FEHLER"
            print(f"{r['arm']:>16} {NAMES[r['src']] if r['src'] >= 0 else '?'}->{NAMES[r['dst']] if r['dst'] >= 0 else '?'} {r['bytes']} B  "
                  f"{r['note']}")
            continue
        r["verdict"] = verdict(r.get("gbs"), ceil, r["bytes"], hg) if r["arm"] != "pingpong" else (
            "ok" if not r.get("timeouts") and not r.get("order_violations") else "FEHLER")
        print(f"{r['arm']:>16} {NAMES[r['src']]:>5}->{NAMES[r['dst']]:<5} {r['bytes']:>9} B  "
              + (f"half_rtt {r.get('half_rtt_us')} us  viol {r.get('order_violations')} tmo {r.get('timeouts')} round1 {r.get('round1_us')} us"
                 if r["arm"] == "pingpong" else
                 f"{r.get('us_med')} us (p90 {r.get('us_p90')})  {r.get('gbs')} GB/s  {r.get('pct')} % of {ceil}  host {hg}")
              + f"  {r['verdict']}" + (f"  note {r['note']}" if r.get("note") else ""))
    return rows


# ------------------------------------------------------------------------------------------------ child
class Bench:
    def __init__(self, rank: int, reps: int, pp_iters: int, timeout_s: int):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.rank, self.reps, self.pp_iters, self.timeout_s = rank, reps, pp_iters, timeout_s
        self.rows: List[Dict[str, Any]] = []
        self.regions: Dict[str, Any] = {}
        self.status: Dict[str, str] = {}

    # -- plumbing ---------------------------------------------------------------------------------------------------------------
    def setup(self, uuids: Sequence[str]) -> None:
        from datetime import timedelta

        torch, dist = self.torch, self.dist
        from flliper.srt.rigmon.card_probe import _inventory

        mine = [g for g in _inventory()[0] if g["uuid"] == uuids[self.rank]][0]
        torch.cuda.set_device(int(mine["cuda_index"]))
        self.dev = torch.device("cuda", int(mine["cuda_index"]))
        to = timedelta(seconds=self.timeout_s)
        dist.init_process_group("gloo", rank=self.rank, world_size=3, timeout=to)
        self.g = dist.new_group([0, 1, 2], backend="gloo", timeout=to)
        self.stream = torch.cuda.Stream(self.dev)
        self.src = torch.empty(64 << 20, dtype=torch.uint8, device=self.dev)
        self.src.view(torch.int32).copy_(torch.arange(16 << 20, dtype=torch.int32, device=self.dev))
        self.dst_local = torch.empty(64 << 20, dtype=torch.uint8, device=self.dev)
        self.pinned = torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)

    def barrier(self) -> None:
        self.dist.barrier(group=self.g)

    def open_regions(self) -> None:
        from flliper.srt.distributed.device_communicators.barlink_user_region import USER_REGION_CHECK_SLOT, open_directed_region

        self.base = 3 * USER_REGION_CHECK_SLOT
        specs = {
            "down": ([0, self.base + SLOT, self.base + SLOT], [(0, 1), (0, 2)]),
            "up": ([self.base + 2 * SLOT, 0, 0], [(1, 0), (2, 0)]),
            "p2p": ([0, self.base + SLOT, self.base + SLOT], [(1, 2), (2, 1)]),
        }
        for name, (sizes, edges) in specs.items():
            rep: Dict[str, Any] = {}
            try:
                reg = open_directed_region(self.g, self.dev, sizes, edges, name=f"d2d-bench-{name}", group="d2d-bench", report=rep)
            except Exception as e:  # noqa: BLE001 -- recorded, the other regions still run
                reg, rep = None, {"stage": "exception", "reason": f"{type(e).__name__}: {e}"}
            self.regions[name] = reg
            self.status[name] = "ok" if reg is not None else f"{rep.get('stage', '?')}: {rep.get('reason', '?')}"

    def edge(self, src: int, dst: int) -> Tuple[Optional[Any], int]:
        """(region, offset of src's slice in dst's region) for the edge src -> dst."""
        if src == 0:
            return self.regions.get("down"), self.base
        if dst == 0:
            return self.regions.get("up"), self.base + (src - 1) * SLOT
        return self.regions.get("p2p"), self.base

    def own_slice(self, writer: int):
        """This rank's own region bytes that ``writer`` writes into (its landing slice)."""
        reg, off = self.edge(writer, self.rank)
        if reg is None or reg.tensor is None:
            return None
        return reg.tensor[off:off + SLOT]

    def view(self, ptr: int, nbytes: int, dtype=None):
        from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView

        t = self.torch.as_tensor(_CudaArrayView(int(ptr), int(nbytes)), device=self.dev)
        return t.view(dtype) if dtype is not None else t

    def timed(self, fn, reps: int) -> List[float]:
        torch = self.torch
        s = self.stream
        out = []
        with torch.cuda.stream(s):
            fn()  # warm-up (first touch of the aperture / kernel load)
            s.synchronize()
            for _ in range(reps):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(s)
                fn()
                e1.record(s)
                e1.synchronize()
                out.append(e0.elapsed_time(e1) * 1e3)
        return out

    def row(self, arm: str, src: int, dst: int, nbytes: int, us: List[float], note: str = "") -> None:
        us = sorted(us)
        med = statistics.median(us)
        self.rows.append({"arm": arm, "src": src, "dst": dst, "bytes": nbytes, "us_med": round(med, 2),
                          "us_p90": round(us[int(0.9 * (len(us) - 1))], 2), "n": len(us),
                          "gbs": round(nbytes / med / 1e3, 3) if med > 0 else None, "note": note})

    def fail(self, arm: str, src: int, dst: int, nbytes: int, exc: BaseException) -> None:
        self.rows.append({"arm": arm, "src": src, "dst": dst, "bytes": nbytes, "note": f"FAILED {type(exc).__name__}: {exc}"[:300]})

    def reps_for(self, n: int) -> int:
        return max(5, self.reps if n < (8 << 20) else self.reps // 5)

    # -- arms -----------------------------------------------------------------------------------------------------------------------
    def bulk_edge(self, src: int, dst: int) -> None:
        """Every bulk arm of the edge src -> dst, run by src (the mapping holder); dst only waits at the barriers."""
        reg, off = self.edge(src, dst)
        if self.rank != src or reg is None:
            return
        z = reg.peers.get(dst)
        if z is None:
            return
        cs = int(self.stream.cuda_stream)
        for n in SIZES:
            target = int(z.dev_ptr) + off + DATA_OFF
            arms = {
                "ce_write_posted": lambda n=n: reg.cuda.memcpy_async(target, int(self.src.data_ptr()), n, cs),
                "ce_write": lambda n=n: (reg.cuda.memcpy_async(target, int(self.src.data_ptr()), n, cs), reg.fence(dst, cs)),
                "ce_read": lambda n=n: reg.cuda.memcpy_async(int(self.dst_local.data_ptr()), target, n, cs),
            }
            for arm, fn in arms.items():
                try:
                    us = self.timed(fn, self.reps_for(n))
                    if n == SIZES[-1] and arm == "ce_write" and getattr(self, "bdfs", None):
                        # the link under load (right after the bulk arm, before the card can drop back to its power-saving state)
                        self.rows.append({"arm": "_link", "src": src, "dst": dst, "bytes": n,
                                          "load": {NAMES[r]: load_link(self.bdfs[r]) for r in (src, dst)}})
                    a_src, a_dst = (dst, src) if arm == "ce_read" else (src, dst)
                    self.row(arm, a_src, a_dst, n, us, "data dst->src, read by src" if arm == "ce_read" else "")
                except Exception as e:  # noqa: BLE001
                    self.fail(arm, src, dst, n, e)
            try:
                pv = self.view(target, n, self.torch.int32)
                sv = self.src[:n].view(self.torch.int32)
                lv = self.dst_local[:n].view(self.torch.int32)
                us = self.timed(lambda: (self.torch.bitwise_or(sv, 0, out=pv), reg.fence(dst, cs)), self.reps_for(n))
                self.row("sm_write", src, dst, n, us, "torch elementwise kernel + a separate CE fence copy, event-timed: two launches "
                         "(~2 x 4-8 us floor at small sizes); the store latency itself is the ping-pong's")
                us = self.timed(lambda: self.torch.bitwise_or(pv, 0, out=lv), self.reps_for(n))
                self.row("sm_read", dst, src, n, us, "data dst->src, loads by src's SMs")
            except Exception as e:  # noqa: BLE001
                self.fail("sm", src, dst, n, e)

    def host_edge(self, src: int, dst: int) -> None:
        """The host-RAM route of the same bytes: D2H on src, H2D on dst (each event-timed; the sum is the route)."""
        if self.rank not in (src, dst):
            return
        torch = self.torch
        for n in SIZES:
            try:
                if self.rank == src:
                    us = self.timed(lambda n=n: self.pinned[:n].copy_(self.src[:n], non_blocking=True), self.reps_for(n))
                else:
                    us = self.timed(lambda n=n: self.dst_local[:n].copy_(self.pinned[:n], non_blocking=True), self.reps_for(n))
                self.rows.append({"arm": "_host_leg", "src": src, "dst": dst, "bytes": n, "leg": "d2h" if self.rank == src else "h2d",
                                  "us_med": round(statistics.median(us), 2)})
            except Exception as e:  # noqa: BLE001
                self.fail("host_leg", src, dst, n, e)
        del torch

    def pingpong(self, a: int, b: int) -> None:
        """a initiates, b answers; each spins on its OWN landing slice for the other's flag. EVERY rank calls this (the barriers are
        group-wide); only a and b act."""
        torch = self.torch
        act = self.rank in (a, b) and _HAS_TRITON
        own = z = None
        off_out = 0
        if act:
            me, other = (a, b) if self.rank == a else (b, a)
            reg_out, off_out = self.edge(me, other)
            own = self.own_slice(other)
            z = reg_out.peers.get(other) if reg_out is not None else None
            if own is None or z is None:
                act = False
                if self.rank == a:
                    self.rows.append({"arm": "pingpong", "src": a, "dst": b, "bytes": 0, "note": "region missing (see regions)"})
        ok_all = [None] * 3
        self.dist.all_gather_object(ok_all, bool(act) or self.rank not in (a, b), group=self.g)
        if not all(ok_all):
            act = False  # one side cannot take part: nobody spins (a lone spinner would only time out)
        out = torch.zeros(5, dtype=torch.int64, device=self.dev)
        if act:  # warm both variants on THIS card first (JIT / module load off the clock of the other card's round 1)
            scratch = torch.zeros(64, dtype=torch.int32, device=self.dev)
            for ini in (True, False):
                launch_pingpong(scratch[0:1], scratch[1:2], scratch[16:32], scratch[32:48], out, 16, 0, 1, ini)
            torch.cuda.synchronize(self.dev)
        for n in PP_SIZES:
            self.barrier()
            if act:
                own[: PP_PAY_OFF + n].zero_()
                torch.cuda.synchronize(self.dev)
            self.barrier()
            if not act:
                continue
            try:
                own_flag = own[PP_FLAG_OFF:PP_FLAG_OFF + 4].view(torch.int32)
                own_pay = own[PP_PAY_OFF:PP_PAY_OFF + n].view(torch.int32)
                peer_flag = self.view(int(z.dev_ptr) + off_out + PP_FLAG_OFF, 4, torch.int32)
                peer_pay = self.view(int(z.dev_ptr) + off_out + PP_PAY_OFF, n, torch.int32)
                launch_pingpong(own_flag, peer_flag, own_pay, peer_pay, out, n // 4, self.pp_iters, int(5e8), self.rank == a)
                torch.cuda.synchronize(self.dev)
                tot, err, viol, done, r1 = (int(x) for x in out.tolist())
                if self.rank == a:
                    self.rows.append({"arm": "pingpong", "src": a, "dst": b, "bytes": n, "iters": self.pp_iters, "rounds_done": done,
                                      "half_rtt_us": pp_half_rtt_us(tot, done), "timeouts": err, "order_violations": viol,
                                      "round1_us": round(r1 / 1e3, 1),
                                      "note": "initiator's %globaltimer over rounds 2.. / 2; round1_us = start skew of the two kernels"})
                else:
                    self.rows.append({"arm": "_pp_responder", "src": a, "dst": b, "bytes": n, "timeouts": err, "order_violations": viol,
                                      "rounds_done": done, "round1_us": round(r1 / 1e3, 1)})
            except Exception as e:  # noqa: BLE001
                self.fail("pingpong", a, b, n, e)

    def concurrent(self) -> None:
        """CE 64 MiB: 5090 -> both 3080s at once; both 3080s -> 5090 at once; 5090 <-> 3080A both ways."""
        torch = self.torch
        n = 64 << 20
        arms = {"fanout_5090_to_both": [(0, 1), (0, 2)], "fanin_both_to_5090": [(1, 0), (2, 0)], "bidir_5090_3080A": [(0, 1), (1, 0)]}
        for name, edges in arms.items():
            mine = [e for e in edges if e[0] == self.rank]
            ok = True
            jobs = []
            for (s, d) in mine:
                reg, off = self.edge(s, d)
                if reg is None or reg.peers.get(d) is None:
                    ok = False
                    continue
                st = torch.cuda.Stream(self.dev)
                jobs.append((reg, int(reg.peers[d].dev_ptr) + off + DATA_OFF, d, st))
            self.barrier()
            if mine and not jobs:
                for (s, d) in mine:
                    self.rows.append({"arm": f"conc:{name}", "src": s, "dst": d, "bytes": n, "note": "FAILED region missing (see regions)"})
                mine = []
            if not mine:
                self.barrier()
                continue
            try:
                for _ in range(2):  # warm
                    for reg, tgt, d, st in jobs:
                        reg.cuda.memcpy_async(tgt, int(self.src.data_ptr()), n, int(st.cuda_stream))
                torch.cuda.synchronize(self.dev)
                t0 = time.perf_counter()
                reps = max(3, self.reps // 10)
                for _ in range(reps):
                    for reg, tgt, d, st in jobs:
                        reg.cuda.memcpy_async(tgt, int(self.src.data_ptr()), n, int(st.cuda_stream))
                        reg.fence(d, int(st.cuda_stream))
                torch.cuda.synchronize(self.dev)
                wall = (time.perf_counter() - t0) / reps * 1e6
                for (s, d) in mine:
                    self.rows.append({"arm": f"conc:{name}", "src": s, "dst": d, "bytes": n, "us_med": round(wall, 1),
                                      "gbs": round(n / wall / 1e3, 3) if ok else None,
                                      "note": "host-clock wall per rep, all of this rank's edges of the arm in flight together"})
            except Exception as e:  # noqa: BLE001
                self.fail(f"conc:{name}", self.rank, -1, n, e)
            self.barrier()

    def run(self) -> None:
        self.open_regions()
        edges = [(0, 1), (0, 2), (1, 0), (2, 0), (1, 2), (2, 1)]
        for s, d in edges:
            self.barrier()
            self.bulk_edge(s, d)
            self.barrier()
            self.host_edge(s, d)
            self.barrier()
        for a, b in ((0, 1), (0, 2), (1, 2)):
            self.barrier()
            self.pingpong(a, b)
            self.barrier()
        self.concurrent()
        self.barrier()
        for reg in self.regions.values():
            if reg is not None:
                try:
                    reg.close()
                except Exception:  # noqa: BLE001
                    pass


def child(args) -> None:
    signal.signal(signal.SIGALRM, lambda *_: os._exit(3))
    signal.alarm(max(60, args.timeout_s))
    rep: Dict[str, Any] = {"rank": args.rank}
    b = None
    try:
        b = Bench(args.rank, args.reps, args.pp_iters, args.timeout_s)
        b.bdfs = [x for x in args.bdfs.split(",") if x] or None
        b.setup(args.uuids.split(","))
        b.run()
    except BaseException as e:  # noqa: BLE001
        rep["failed"] = f"{type(e).__name__}: {e}"
    try:  # formhp-d2d-1029 (Q1 MUSS 2): this rank's card -- DevCtl / RO and GPU_DIRECT_RDMA_WRITES_ORDERING -- into the JSON
        import torch

        from flliper.srt.layers.moe.formhp_peer_order import card_facts

        rep["order_facts"] = card_facts(torch.device("cuda", torch.cuda.current_device()))
    except Exception as e:  # noqa: BLE001
        rep["order_facts"] = {"error": f"{type(e).__name__}: {e}"}
    if b is not None:
        rows = b.rows
        # the host route: this rank's legs; the parent joins D2H (src) + H2D (dst) into one "host" row per (src, dst, bytes)
        rep.update(regions=b.status, rows=rows)
    print(MARKER + json.dumps(rep), flush=True)
    os._exit(0)


def join_host_legs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every (src, dst, bytes) with both legs -> one ``host`` row: us = d2h + h2d (sequential route), GB/s from that."""
    legs: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    out = [r for r in rows if r["arm"] != "_host_leg"]
    for r in rows:
        if r["arm"] == "_host_leg" and r.get("us_med") is not None:
            legs.setdefault((r["src"], r["dst"], r["bytes"]), {})[r["leg"]] = r["us_med"]
    for (s, d, n), lg in sorted(legs.items()):
        if "d2h" in lg and "h2d" in lg:
            us = lg["d2h"] + lg["h2d"]
            out.append({"arm": "host", "src": s, "dst": d, "bytes": n, "us_med": round(us, 2), "us_p90": None,
                        "gbs": round(n / us / 1e3, 3) if us > 0 else None, "note": f"d2h {lg['d2h']} + h2d {lg['h2d']} us"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--pp-iters", type=int, default=2000)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true", help="resolve the cards and print the physics, measure nothing")
    ap.add_argument("--force", action="store_true", help="run although NVML lists compute processes on the cards")
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--uuids", default="")
    ap.add_argument("--bdfs", default="")
    args = ap.parse_args()
    if args.rank >= 0:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())
