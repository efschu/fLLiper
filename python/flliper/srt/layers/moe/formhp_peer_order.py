# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029 FORMHP-PEER-ORDER: the boot probe of payload -> flag ordering on the four production edges of the captured exchange.

Why: since 93529e7a7 the captured decode puts (the 5090's request put / grid put to both 3080s, each 3080's partial put / grid put to the
5090) order payload before flag with FENCE_ONCE (block barrier + one ``fence.sc.sys``) and the ``st.release.sys`` flag store ALONE -- the
non-posted read-back between them is gone (FLLIPER_FORMHP_KERNEL_NO_READBACK). Visibility on this topology is established
(98 tries with RO on, both directions, the whole slot complete at the first scan after the
flag; the earlier "flag before payload" signature was a geometry bug -- sorted sg entries in ``_bind_region`` / ``connect_peer``, fix
a3b96b9376 -- not an ordering problem). This probe is the per-boot INSURANCE against a platform change (driver, BIOS, the RO bit of a card,
a different switch): it runs the REAL put kernels in their production form (FENCE_ONCE per the switch, no read-back) in the production
windows at the production sizes (8 rows ~41 KB, the max decode rows ~250 KB), all four edges in flight at once, with a round-dependent
pattern in every u32 of the payload that the receiver checks word by word after the flag. Beside the rounds every card copies to and from the host's memory without a pause (:class:`BusLoad`): on an idle
bus a payload and its flag travel alone, which they never do in a server that moves experts and K/V beside its rounds. An edge that shows one wrong word (or does not
finish) gets the read-back back for EXACTLY that edge (FORMHP_READBACK_SEAT0/1 in the host's endpoint, FORMHP_READBACK_ON in that peer's),
named in a WARNING line; the other edges stay without it.

Rank agreement (R11 shape): every rank runs its half; the results go to rank 0 (the host = the front of the exchange), which decides; its
verdict is distributed with a second gather and applied identically on every rank. Three gathers on every rank, whatever happens locally.

Before the graph captures: called from ``formhp_construct.construct_rank`` right after the exchange exists -- the endpoints of the captured
windows (``formhp_graph_ops.xchg_endpoint``, ``formhp_peer_graph.peer_endpoint``) read the verdict through :func:`host_seat_readback` /
:func:`peer_readback`. The probe's own endpoints are built with ``readback=False`` (what is probed is the configuration without it).

Switch: ``FLLIPER_FORMHP_PEER_ORDER`` (default on; 0 = no probe: the read-back stays as FLLIPER_FORMHP_KERNEL_NO_READBACK says, UNTESTED,
named). ``FLLIPER_FORMHP_PEER_ORDER_ROUNDS`` rounds per row size (default 4096), ``FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS`` per wait (250).

Every line also names, per card, the PCIe Device Control word (Relaxed Ordering bit, from the config space) and
``CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`` (Q1 MUSS 2): a probe result holds for the state it ran in.

Templates (adopted, not copied): nccl-tests' data check (a pattern that depends on the iteration, every element compared, wrong elements
counted instead of aborting), cuda-samples p2pBandwidthLatencyTest (flag spin + payload over a peer mapping), the boot self-tests of this
directory (FORMHP-PUTGRID / FORMHP-PEERPUTGRID / FORMHP-ZC-FOLD: default on, self-test, named fall-back).
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEER-ORDER"
u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32
vp = ctypes.c_void_p

#: formhp_xchg_kernels.cu FORMHP_ORDER_* (kinds, mode bits, stats words, threads)
KIND_REQUEST, KIND_PARTIAL = 0, 1
SRC_BF16, WIRE_F32 = 1, 2
STATS_WORDS = 16
THREADS = 256
STATS = ("ok", "bad", "words_bad", "first_round", "first_word", "timeout", "late", "persist", "hdr_bad", "wait_max_ns", "skipped",
         "last_round", "wait_sum_ns")
#: pattern salts: the request (both seats get the same request), the partial of seat s = SALT_UP + s (a cross-wired seat is caught too)
SALT_DOWN, SALT_UP = 0x0D0E, 0x0A10
#: ids of the probe's requests are drawn from [0, PROBE_EXPERTS) (its own zero tier row: the put's seat count reads tier_row[id])
PROBE_EXPERTS = 256
WO_NAMES = {0: "NONE", 100: "OWNER", 200: "ALL_DEVICES"}
CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING = 118
DEVCTL_RO, DEVCTL_NOSNOOP = 0x0010, 0x0800


# ---------------------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------------------
def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the raw environment
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        if isinstance(default, bool):
            return raw.strip().lower() not in ("0", "false", "off", "no")
        return type(default)(raw)


def probe_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_ORDER`` (default on)."""
    return bool(_env("FLLIPER_FORMHP_PEER_ORDER", True))


def probe_rounds() -> int:
    """``FLLIPER_FORMHP_PEER_ORDER_ROUNDS``: rounds per row size (default 4096, at least 16)."""
    return max(16, int(_env("FLLIPER_FORMHP_PEER_ORDER_ROUNDS", 4096)))


def probe_deadline_ns() -> int:
    """``FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS``: deadline of one flag / credit wait (default 250 ms)."""
    return max(1, int(_env("FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS", 250))) * 1_000_000


def bound95(n: int) -> float:
    """One-sided 95 % upper bound of a per-put failure rate after ``n`` clean transfers (zero failures): -ln(0.05) / n (~3 / n)."""
    return -math.log(0.05) / n if n > 0 else 1.0


# ---------------------------------------------------------------------------------------------------------------------------
# the verdict of this process (set once per boot; read by the endpoint builders)
# ---------------------------------------------------------------------------------------------------------------------------
_VERDICT: Optional[Dict[str, Any]] = None
_LOCK = threading.Lock()


def set_verdict(v: Optional[Mapping[str, Any]]) -> None:
    global _VERDICT
    with _LOCK:
        _VERDICT = None if v is None else dict(v)


def get_verdict() -> Optional[Dict[str, Any]]:
    with _LOCK:
        return None if _VERDICT is None else dict(_VERDICT)


def host_seat_readback() -> Tuple[bool, ...]:
    """The host's request edges (seat 0, seat 1, ... -- one per partner, formhp-v100-1106) that need the read-back back (the probe failed
    or could not decide them). No verdict in this process (no probe ran: CPU tests, a tool) = (False, False): FLLIPER_FORMHP_KERNEL_NO_READBACK
    alone decides, as before."""
    v = get_verdict()
    if v is None:
        return False, False
    d = v.get("down", (False, False))
    return tuple(bool(x) for x in d)


def peer_readback(seat: int) -> bool:
    """The partial edge of the peer in ``seat`` needs the read-back back (see :func:`host_seat_readback`)."""
    v = get_verdict()
    if v is None:
        return False
    return bool(v.get("up", (False, False))[int(seat)])


# ---------------------------------------------------------------------------------------------------------------------------
# card facts (Q1 MUSS 2): PCIe DevCtl (Relaxed Ordering / No Snoop) + GPU_DIRECT_RDMA_WRITES_ORDERING
# ---------------------------------------------------------------------------------------------------------------------------
def devctl_from_config(raw: bytes) -> Optional[int]:
    """The PCI Express Device Control word out of a config-space dump (the capability list from 0x34, cap id 0x10, DevCtl at +8); None when
    the dump is the unprivileged 64-byte view or carries no PCIe capability."""
    if len(raw) < 0x40:
        return None
    if not (int.from_bytes(raw[0x06:0x08], "little") & 0x10):  # Status: capabilities list
        return None
    ptr, seen = raw[0x34] & 0xFC, 0
    while ptr >= 0x40 and ptr + 2 <= len(raw) and seen < 48:
        if raw[ptr] == 0x10:
            return int.from_bytes(raw[ptr + 8: ptr + 10], "little") if ptr + 10 <= len(raw) else None
        ptr, seen = raw[ptr + 1] & 0xFC, seen + 1
    return None


def ro_from_lspci(text: str) -> Optional[int]:
    """``RlxdOrd+`` / ``RlxdOrd-`` of the DevCtl block of ``lspci -vvv`` (1 / 0), None when not printed (no privileges)."""
    i = text.find("DevCtl:")
    m = re.search(r"RlxdOrd([+-])", text[i:] if i >= 0 else "")
    return None if m is None else (1 if m.group(1) == "+" else 0)


def pci_devctl(bdf: str, root: str = "/sys/bus/pci/devices") -> Tuple[Optional[int], Optional[int], str]:
    """(DevCtl word or None, RO bit or None, source) of the card at ``bdf`` ('0000:15:00.0'): the config space first, ``lspci`` second."""
    try:
        with open(os.path.join(root, bdf.lower(), "config"), "rb") as f:
            word = devctl_from_config(f.read(4096))
        if word is not None:
            return word, 1 if word & DEVCTL_RO else 0, "config"
    except OSError:
        pass
    try:
        out = subprocess.run(["lspci", "-vvv", "-s", bdf], capture_output=True, text=True, timeout=10).stdout
        return None, ro_from_lspci(out), "lspci"
    except Exception:  # noqa: BLE001 -- no lspci in the container: unknown, printed as '?'
        return None, None, "none"


def writes_ordering(ordinal: int) -> Optional[int]:
    """``CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`` of the CUDA device ``ordinal`` of this process (0 NONE / 100 OWNER / 200 ALL)."""
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        dev, val = ctypes.c_int(0), ctypes.c_int(-1)
        if cu.cuDeviceGet(ctypes.byref(dev), int(ordinal)) != 0:
            cu.cuInit(0)
            if cu.cuDeviceGet(ctypes.byref(dev), int(ordinal)) != 0:
                return None
        if cu.cuDeviceGetAttribute(ctypes.byref(val), CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, dev) != 0:
            return None
        return int(val.value)
    except Exception:  # noqa: BLE001
        return None


def card_facts(device: Any) -> Dict[str, Any]:
    """Name, PCI address, DevCtl / RO / No Snoop and WRITES_ORDERING of this process's card (every field None when not readable)."""
    out: Dict[str, Any] = {"name": None, "bdf": None, "devctl": None, "ro": None, "nosnoop": None, "devctl_src": "none", "wo": None}
    try:
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        p = torch.cuda.get_device_properties(idx)
        out["name"] = str(p.name)
        out["bdf"] = f"{int(p.pci_domain_id):04x}:{int(p.pci_bus_id):02x}:{int(p.pci_device_id):02x}.0"
        out["wo"] = writes_ordering(idx)
    except Exception:  # noqa: BLE001 -- a CPU process / no properties: the facts stay unknown
        return out
    word, ro, src = pci_devctl(out["bdf"])
    out.update(devctl=word, ro=ro, devctl_src=src, nosnoop=None if word is None else (1 if word & DEVCTL_NOSNOOP else 0))
    return out


def short_name(f: Mapping[str, Any]) -> str:
    name = str(f.get("name") or "?")
    m = re.search(r"(\d{4})\b", name)
    bdf = str(f.get("bdf") or "?")
    return f"{m.group(1) if m else name.replace(' ', '_')}@{bdf[5:] if len(bdf) > 5 else bdf}"


def facts_text(f: Mapping[str, Any]) -> str:
    q = lambda v: "?" if v is None else str(v)  # noqa: E731
    wo = f.get("wo")
    return (f"{short_name(f)} devctl={'?' if f.get('devctl') is None else hex(int(f['devctl']))} ro={q(f.get('ro'))} "
            f"nosnoop={q(f.get('nosnoop'))} wo={'?' if wo is None else WO_NAMES.get(int(wo), str(wo))}({q(wo)})")


# ---------------------------------------------------------------------------------------------------------------------------
# ctypes mirrors of FormhpOrderTx / FormhpOrderRx (formhp_order_abi checks them)
# ---------------------------------------------------------------------------------------------------------------------------
def _tx_fields(ln: int):
    return [
        ("src", vp), ("ids", vp), ("w", vp), ("credit", vp * ln), ("state", vp), ("stats", vp), ("deadline_ns", u64), ("n_credit", u32),
        ("kind", u32), ("mode", u32), ("salt", u32), ("rows", u32), ("hidden", u32), ("topk", u32), ("n_experts", u32),
    ]


def _rx_fields(ln: int):
    return [
        ("slot", vp * ln), ("flag", vp * ln), ("credit", vp * ln), ("state", vp), ("stats", vp), ("deadline_ns", u64), ("layers_per_round", u64),
        ("max_uses_per_window", u64), ("counter_base", u32), ("layer", u32), ("kind", u32), ("mode", u32), ("salt", u32 * ln), ("rows", u32),
        ("hidden", u32), ("topk", u32), ("n_experts", u32), ("lanes", u32),
        ("hdr1", u32),  # header word 1 the request lane must carry: 0 (two-partner probe; was pad_) or HDR_PROBE (N-partner probe)
    ]


class OrderTxC(ctypes.Structure):  # FormhpOrderTx (two lanes)
    _fields_ = _tx_fields(2)


class OrderRxC(ctypes.Structure):  # FormhpOrderRx (two lanes)
    _fields_ = _rx_fields(2)


#: formhp-v100-1106: the N-lane forms of the host's probe structs (FormhpOrderTxN / FormhpOrderRxN, FORMHP_XCHG_MAX_PEERS lanes)
MAX_LANES = 6


class OrderTxNC(ctypes.Structure):
    _fields_ = _tx_fields(MAX_LANES)


class OrderRxNC(ctypes.Structure):
    _fields_ = _rx_fields(MAX_LANES)


#: request header word 1 flags of a probe round / of the probe's end (formhp_xchg_kernels.cu FORMHP_XCHG_HDR_PROBE / _PROBE_END)
HDR_PROBE, HDR_PROBE_END = 0x80000000, 0x40000000


def abi_n_expected() -> Tuple[int, ...]:
    from flliper.srt.layers.moe.formhp_graph_ops import XchgEndpointNC

    return (ctypes.sizeof(OrderTxNC), ctypes.sizeof(OrderRxNC), OrderRxNC.lanes.offset, OrderRxNC.hdr1.offset, OrderTxNC.n_experts.offset,
            HDR_PROBE, HDR_PROBE_END, XchgEndpointNC.hdr_flags.offset)


def abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(OrderTxC), ctypes.sizeof(OrderRxC), OrderRxC.lanes.offset, OrderTxC.n_experts.offset, STATS_WORDS, THREADS)


def check_abi(lib: Any) -> None:
    fn = getattr(lib, "formhp_order_abi", None)
    if fn is None:
        raise RuntimeError("the kernel library has no formhp_order_abi (built before formhp-d2d-1029 FORMHP-PEER-ORDER)")
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 6)()
    if fn(buf, 6) != 6 or tuple(buf) != abi_expected():
        raise RuntimeError(f"FORMHP-PEER-ORDER ABI drift: library {tuple(buf)} python {abi_expected()}")


def check_abi_n(lib: Any) -> None:
    """formhp-v100-1106: the N-lane structs + the header flags of the library against the mirrors (a library without them refuses)."""
    fn = getattr(lib, "formhp_order_n_abi", None)
    if fn is None:
        raise RuntimeError("the kernel library has no formhp_order_n_abi (built before the N-partner order probe)")
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 8)()
    if fn(buf, 8) != 8 or tuple(buf) != abi_n_expected():
        raise RuntimeError(f"FORMHP-PEER-ORDER N-lane ABI drift: library {tuple(buf)} python {abi_n_expected()}")


def set_cuda_argtypes(lib: Any) -> None:
    from flliper.srt.formhp_peer_graph import PeerEndpointC
    from flliper.srt.layers.moe.formhp_graph_ops import DoorEndpointC, XchgEndpointC, XchgEndpointNC

    check_abi(lib)
    cs = ctypes.c_void_p
    lib.formhp_order_host_run.argtypes = [XchgEndpointC, DoorEndpointC, OrderTxC, OrderRxC, vp, u32, vp, vp, vp, vp, vp, i32, u32, u32, cs, cs]
    lib.formhp_order_host_run.restype = ctypes.c_int
    lib.formhp_order_peer_run.argtypes = [PeerEndpointC, OrderTxC, OrderRxC, vp, i32, u32, u32, cs, cs]
    lib.formhp_order_peer_run.restype = ctypes.c_int
    if getattr(lib, "formhp_order_n_abi", None) is not None:  # formhp-v100-1106: the N-partner host run, END poke, peek, read-back timing
        check_abi_n(lib)
        lib.formhp_order_host_run_n.argtypes = [XchgEndpointNC, DoorEndpointC, OrderTxNC, OrderRxNC, vp, u32, vp, vp, vp, vp, vp, i32, u32, u32,
                                                cs, cs]
        lib.formhp_xchg_launch_poke.argtypes = [vp, u32, u32, u32, u32, vp, u32, cs]
        lib.formhp_xchg_launch_peek_u64.argtypes = [vp, vp, u32, cs]
        lib.formhp_xchgn_launch_readback_time.argtypes = [XchgEndpointNC, u32, vp, cs]
        for name in ("formhp_order_host_run_n", "formhp_xchg_launch_poke", "formhp_xchg_launch_peek_u64", "formhp_xchgn_launch_readback_time"):
            getattr(lib, name).restype = ctypes.c_int


def _u32(v: int) -> int:
    return int(v) & 0xFFFFFFFF


def _i32(v: int) -> int:
    v = _u32(v)
    return v - (1 << 32) if v >= (1 << 31) else v


# ---------------------------------------------------------------------------------------------------------------------------
# launchers: the CUDA one (two streams, the library's launch loops); tests inject the host simulation
# ---------------------------------------------------------------------------------------------------------------------------
class CudaOrderLauncher:
    def __init__(self, lib: Any, device: Any):
        set_cuda_argtypes(lib)
        self.lib = lib
        self.s_tx = torch.cuda.Stream(device=device)
        self.s_rx = torch.cuda.Stream(device=device)

    def host_run(self, p: "OrderProbe", rows: int, r0: int, rounds: int) -> None:
        a = p.host_args
        fn = self.lib.formhp_order_host_run if p.n == 2 else self.lib.formhp_order_host_run_n
        rc = fn(p.xep, p.dep, p.tx, p.rx, a["tier"], PROBE_EXPERTS, a["seat_ctl"], a["door_ids"], a["door_w"], a["door_ctl"], a["grid_ctl"],
                a["unroll"], _u32(r0), _u32(rounds), self.s_tx.cuda_stream, self.s_rx.cuda_stream)
        if rc != 0:
            raise RuntimeError(f"formhp_order_host_run{'' if p.n == 2 else '_n'}(rows {rows}) returned {rc}")

    # formhp-v100-1106: the external partners' END, their counters, the read-back timing (one small launch each, synchronised)
    def poke(self, slot: int, hdr: Sequence[int], flag: int, value: int) -> None:
        rc = self.lib.formhp_xchg_launch_poke(slot, *(_u32(h) for h in hdr), flag, _u32(value), self.s_tx.cuda_stream)
        if rc != 0:
            raise RuntimeError(f"formhp_xchg_launch_poke returned {rc}")
        self.s_tx.synchronize()

    def peek(self, src: int, n: int) -> List[int]:
        out = torch.zeros(int(n), dtype=torch.int64, device=self.s_tx.device)
        rc = self.lib.formhp_xchg_launch_peek_u64(src, out.data_ptr(), int(n), self.s_tx.cuda_stream)
        if rc != 0:
            raise RuntimeError(f"formhp_xchg_launch_peek_u64 returned {rc}")
        self.s_tx.synchronize()
        return [int(v) for v in out.cpu().tolist()]

    def readback_time(self, xepn: Any, reads: int) -> List[int]:
        out = torch.zeros(MAX_LANES, dtype=torch.int64, device=self.s_tx.device)
        rc = self.lib.formhp_xchgn_launch_readback_time(xepn, _u32(reads), out.data_ptr(), self.s_tx.cuda_stream)
        if rc != 0:
            raise RuntimeError(f"formhp_xchgn_launch_readback_time returned {rc}")
        self.s_tx.synchronize()
        return [int(v) for v in out.cpu().tolist()[: int(xepn.n_peers)]]

    def peer_run(self, p: "OrderProbe", rows: int, r0: int, rounds: int) -> None:
        a = p.peer_args
        rc = self.lib.formhp_order_peer_run(p.pep, p.tx, p.rx, a["grid_ctl"], a["grid_blocks"], _u32(r0), _u32(rounds), self.s_tx.cuda_stream,
                                            self.s_rx.cuda_stream)
        if rc != 0:
            raise RuntimeError(f"formhp_order_peer_run(rows {rows}) returned {rc}")

    def sync(self) -> None:
        self.s_tx.synchronize()
        self.s_rx.synchronize()


class BusLoad:
    """``with BusLoad(device) as load:`` -- copies from the host's memory to this card and back, both ways at once and ``DEPTH`` deep, on two streams of their own, until the block ends. ``load.mib`` = what
    went over the bus. A load that cannot be made is named (``load.why``) and the block runs without it. Nothing on a CPU (``on``: the tests')."""

    MIB, DEPTH = 8, 3

    def __init__(self, device: Any, on: Optional[bool] = None):
        self.dev = torch.device(device)
        self.cuda = self.dev.type == "cuda"
        self.on = self.cuda if on is None else bool(on)
        self.copies, self.why = 0, ""
        self._stop, self._started = threading.Event(), threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def mib(self) -> int:
        return self.copies * self.MIB

    def __enter__(self) -> "BusLoad":
        if self.on:
            self._thread = threading.Thread(target=self._go, name="formhp-peer-order-load", daemon=True)
            self._thread.start()
            self._started.wait(10.0)                                                              # the first copies are on their way before the first round is
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(30.0)
            if self._thread.is_alive():
                self.why = self.why or "its copies did not end"
            self._thread = None

    def _lane(self, down: bool) -> Tuple[Any, torch.Tensor, torch.Tensor, List[Any]]:
        n = self.MIB << 20
        if self.cuda:
            from flliper.srt.formhp_capture_gate import gated_pin

            here, there = torch.empty(n, dtype=torch.uint8, device=self.dev), gated_pin(torch.zeros, n, dtype=torch.uint8, what="peerorder.load")
        else:
            here, there = torch.empty(n, dtype=torch.uint8), torch.zeros(n, dtype=torch.uint8)
        return (torch.cuda.Stream(device=self.dev) if self.cuda else None), (here if down else there), (there if down else here), []

    def _go(self) -> None:
        lanes: List[Any] = []
        try:
            if self.cuda:
                torch.cuda.set_device(self.dev)
            lanes = [self._lane(True), self._lane(False)]
            while not self._stop.is_set():
                full = True
                for stream, dst, src, under_way in lanes:
                    while under_way and (not self.cuda or under_way[0].query()):
                        under_way.pop(0)
                        self.copies += 1
                    if len(under_way) >= self.DEPTH:
                        continue
                    full = False
                    if self.cuda:
                        with torch.cuda.stream(stream):
                            dst.copy_(src, non_blocking=True)
                        done = torch.cuda.Event()
                        done.record(stream)
                        under_way.append(done)
                    else:
                        dst.copy_(src)
                        under_way.append(None)
                self._started.set()
                if full:
                    time.sleep(0.0001)
        except Exception as exc:  # noqa: BLE001 -- the rounds count without it, too
            self.why = f"{type(exc).__name__}: {exc}"[:200]
        finally:
            self._started.set()
            for stream, *_rest in lanes:
                if stream is not None:
                    stream.synchronize()


# ---------------------------------------------------------------------------------------------------------------------------
# one rank's half of the probe
# ---------------------------------------------------------------------------------------------------------------------------
class OrderProbe:
    """This rank's half: buffers, endpoints, the windows' touched ranges (snapshot -> restore), the flag / credit words initialised.

    Host:  tx = its request (credits: the 3080s' words in the HOST window at host_part_arrive_flag(seat, 1)), rx = both partials (credit:
           the 3080's word at peer_part_consumed_flag(1) in THAT 3080's window). The put = the grid put when FLLIPER_FORMHP_PUT_GRID and the
           library have it (the production put), else the one-block put; its door is a private scratch (the probe never touches the door).
    Peer:  tx = its partial (credit: its OWN window at peer_part_consumed_flag(1)), rx = its request (credit: the host window at
           host_part_arrive_flag(seat, 1)). The put = the grid put when FLLIPER_FORMHP_PEER_PUT_GRID and the library have it, else one block.
    Slot 1's flag words are the credits (the decode window uses slot 0 only, buffer_depth >= 2); everything touched is restored."""

    def __init__(self, ex: Any, device: Any, *, rows: Sequence[int], rounds: int, deadline_ns: int, src_bf16: bool = False,
                 lib: Any = None, host_grid: Optional[bool] = None, peer_grid: Optional[bool] = None, external: Sequence[int] = ()):
        g = ex.geometry
        #: formhp-v100-1106: the partner count and the EXTERNAL seats (partners outside the TP world: they answer the flagged requests
        #: themselves -- serve_external_probe -- and take no part in the gathers; the host collects their counters after the END)
        self.n = len(tuple(g.peers))
        self.external = tuple(sorted(int(x) for x in external))
        if int(g.buffer_depth) < 2:
            raise RuntimeError(f"buffer_depth {g.buffer_depth}: no slot-1 flag words for the probe's credits")
        self.ex, self.g = ex, g
        self.dev = torch.device(device)
        self.is_host = bool(ex.is_host)
        self.rank = int(ex.rank)
        self.rows = tuple(sorted({int(r) for r in rows if 0 < int(r) <= int(g.max_decode_rows)}))
        if not self.rows:
            raise RuntimeError(f"no probe row size in 1..{g.max_decode_rows}")
        self.rounds = int(rounds)
        self.deadline_ns = int(deadline_ns)
        self.layer = int(g.layers_per_round) - 1  # the last layer: the host put stores h to both seats whatever the tier row says
        self.H, self.K = int(g.hidden_size), int(g.top_k)
        self.lib = lib
        self.src_bf16 = bool(src_bf16)
        self.part_bytes = int(g.partial_dtype(1, 1).itemsize)
        self.mode = (SRC_BF16 if self.src_bf16 else 0) | (WIRE_F32 if self.part_bytes == 4 else 0)
        self._snap: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
        self.state = torch.zeros(8, dtype=torch.int64, device=self.dev)
        self.tx_stats = torch.zeros(STATS_WORDS, dtype=torch.int64, device=self.dev)
        self.rx_stats = torch.zeros(max(2, self.n) * STATS_WORDS, dtype=torch.int64, device=self.dev)
        self.keep: List[torch.Tensor] = []
        self.host_grid, self.peer_grid = host_grid, peer_grid
        self.put_form = "?"
        self.salt_up = SALT_UP + (0 if self.is_host else int(g.seat_of(self.rank)))
        try:
            if self.is_host:
                self._build_host()
            else:
                self._build_peer()
        except BaseException:
            self.restore()  # a build that failed after touching the window leaves it as it found it
            raise

    # -- windows ------------------------------------------------------------------------------------------------------
    def _win(self) -> torch.Tensor:
        return self.ex.window

    def _home(self, seat: int) -> int:
        """qwen-uebertrag-1223 (q16): what an address of seat ``seat`` in the host's inbox is moved by (``FormhpExchangeV2._home``): its answers may land in a region of the host card."""
        f = getattr(self.ex, "_home", None)
        return int(f(seat)) if f is not None else 0

    def _at(self, off: int) -> Tuple[torch.Tensor, int]:
        f = getattr(self.ex, "_at", None)
        return f(int(off)) if f is not None else (self._win(), int(off))

    def _inbox(self, seat: int) -> int:
        """The device address the window offsets of seat ``seat`` count from."""
        f = getattr(self.ex, "inbox_ptr", None)
        return int(f(seat)) if f is not None else int(self._win().data_ptr())

    def _touch(self, off: int, n: int) -> None:
        W, off = self._at(off)
        lo, hi = max(0, int(off)), min(int(W.numel()), int(off) + int(n))
        if hi > lo:
            self._snap.append((W, lo, W[lo:hi].clone()))

    def _set_u32(self, off: int, value: int) -> None:
        W, off = self._at(off)
        W[off: off + 4].view(torch.int32).fill_(_i32(value))

    def use_of(self, r: int) -> int:
        g = self.g
        return _u32(int(self.ex._counter_base) + (int(r) * int(g.layers_per_round) + self.layer) * int(g.max_uses_per_window) + 1)

    def restore(self) -> None:
        cards = {self._win().device} if self._win().is_cuda else set()
        for W, lo, t in reversed(self._snap):
            W[lo: lo + t.numel()].copy_(t)
            if W.is_cuda:
                cards.add(W.device)
        self._snap = []
        for d in cards:
            torch.cuda.synchronize(d)

    def _alloc(self, nbytes: int, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
        t = torch.zeros(int(nbytes) + 256, dtype=torch.uint8, device=self.dev)
        self.keep.append(t)
        off = (-int(t.data_ptr())) % 256
        return t[off: off + int(nbytes)].view(dtype)

    # -- the host's half ----------------------------------------------------------------------------------------------
    def _build_host(self) -> None:
        from flliper.srt.layers.moe import formhp_door as D
        from flliper.srt.layers.moe import formhp_graph_ops as ops

        g, H, K, R = self.g, self.H, self.K, int(self.g.max_decode_rows)
        n = self.n
        self.xep = ops.xchg_endpoint(self.ex, int(self.state.data_ptr()), deadline_ns=self.deadline_ns, readback=False)
        if n != 2:  # formhp-v100-1106: the N-partner endpoint copy flags every request as a probe round (header word 1)
            self.xep.hdr_flags = HDR_PROBE
        self.readback_word = int(self.xep.readback)
        # touched in the host window: the flag block (partial flags, slot-1 credits, the consumed word the peer put raises), every seat's slot 0
        for home in sorted({0} | {self._home(s) for s in range(n)}):
            self._touch(home, int(g.host_flag_bytes))
        for s in range(n):
            self._touch(g.host_part_slot(s, 0) + self._home(s), 16 + R * H * 4)
        for s in range(n):
            self._set_u32(g.host_part_arrive_flag(s, 0) + self._home(s), self.use_of(0))
            self._set_u32(g.host_part_arrive_flag(s, 1) + self._home(s), 0)
        rows_max = max(self.rows)
        self.h = self._alloc(rows_max * H * 2, torch.int32)
        self.ids = self._alloc(rows_max * K * 4, torch.int32)
        self.w = self._alloc(rows_max * K * 4, torch.int32)
        tx = OrderTxC() if n == 2 else OrderTxNC()
        tx.src, tx.ids, tx.w = self.h.data_ptr(), self.ids.data_ptr(), self.w.data_ptr()
        for s in range(n):
            tx.credit[s] = self._inbox(s) + g.host_part_arrive_flag(s, 1)
        tx.state, tx.stats, tx.deadline_ns, tx.n_credit = self.state.data_ptr(), self.tx_stats.data_ptr(), self.deadline_ns, n
        tx.kind, tx.mode, tx.salt, tx.hidden, tx.topk, tx.n_experts = KIND_REQUEST, 0, SALT_DOWN, H, K, PROBE_EXPERTS
        rx = OrderRxC() if n == 2 else OrderRxNC()
        for s in range(n):
            rx.slot[s] = self._inbox(s) + g.host_part_slot(s, 0)
            rx.flag[s] = self._inbox(s) + g.host_part_arrive_flag(s, 0)
            rx.credit[s] = int(self.xep.peer_win[s]) + g.peer_part_consumed_flag(1)
            rx.salt[s] = SALT_UP + s
        rx.state, rx.stats, rx.deadline_ns = self.state.data_ptr(), self.rx_stats.data_ptr(), self.deadline_ns
        rx.layers_per_round, rx.max_uses_per_window, rx.counter_base = g.layers_per_round, g.max_uses_per_window, int(self.xep.counter_base)
        rx.layer, rx.kind, rx.mode, rx.hidden, rx.topk, rx.n_experts, rx.lanes = self.layer, KIND_PARTIAL, 0, H, K, PROBE_EXPERTS, n
        self.tx, self.rx = tx, rx
        # the grid put's door: a private scratch (geometry of the decode rows), never the real door
        nslot = 2
        lay = D.MailboxLayout(max_rows=R, hidden=H, topk=K, nslot=nslot)
        door = self._alloc(lay.total_bytes)
        dep = ops.DoorEndpointC()
        dep.door, dep.d_state, dep.trace = door.data_ptr(), self.state.data_ptr(), None
        for i in range(ops.C["FORMHP_ABORT_MAX_PARTICIPANTS"]):
            dep.mirrors[i] = None
        dep.geom = ops.GeomC(R, H, K, nslot)
        dep.deadline_ns, dep.layers_per_round, dep.self_, dep.n_mirrors = self.deadline_ns, g.layers_per_round, 0, 0
        dep.probe_mask, dep.load_mode, dep.claim_mode = int(ops.C["FORMHP_DOOR_PROBE_MASK"]), 0, 0
        self.dep = dep
        tier = self._alloc(PROBE_EXPERTS)
        seat_ctl = self._alloc(8 * ops.seat_ctl_words_of(self.xep), torch.int64)
        door_ids = self._alloc(rows_max * K * 4, torch.int32)
        door_ids.fill_(-1)
        door_w = self._alloc(rows_max * K * 4, torch.float32)
        door_ctl = self._alloc(8 * ops.DOOR_CTL_WORDS, torch.int64)
        grid = self.host_grid
        if grid is None:
            grid = ops.put_grid_enabled() and self.lib is not None and bool(ops.set_grid_argtypes(self.lib))
        grid = bool(grid) and R <= ops.DOOR_ROWS_MAX
        grid_ctl = self._alloc(8 * ops.GRID_CTL_WORDS, torch.int64) if grid else None
        self.put_form = "grid" if grid else "one-block"
        self.host_args = dict(tier=tier.data_ptr(), seat_ctl=seat_ctl.data_ptr(), door_ids=door_ids.data_ptr(), door_w=door_w.data_ptr(),
                              door_ctl=door_ctl.data_ptr(), grid_ctl=grid_ctl.data_ptr() if grid_ctl is not None else None,
                              unroll=int(ops.PUTGRID_UNROLL))
        self._fin()

    def set_peer_modes(self, modes: Sequence[int]) -> None:
        """The host verifies each seat's partial against that peer's put form (bf16 / fp32 source and wire, from gather A; an external seat
        answers in external_mode(geometry))."""
        self.rx.mode = int(modes[0])  # one mode word for every lane: the peers share the geometry; a mixed src form is refused below
        if any(int(m) != int(modes[0]) for m in modes):
            raise RuntimeError(f"the peers put different partial forms (modes {list(map(int, modes))})")

    # -- a peer's half ------------------------------------------------------------------------------------------------
    def _build_peer(self) -> None:
        from flliper.srt import formhp_peer_graph as pg

        g, H, K, R = self.g, self.H, self.K, int(self.g.max_decode_rows)
        seat = int(g.seat_of(self.rank))
        self.seat = seat
        self.pep = pg.peer_endpoint(self.ex, int(self.state.data_ptr()), deadline_ns=self.deadline_ns, readback=False, src_bf16=self.src_bf16)
        ow, hw = int(self.pep.own_win), int(self.pep.host_win)
        self.readback_word = int(self.pep.readback)
        self._touch(0, int(g.peer_flag_bytes))
        self._touch(g.peer_req_slot(0), 16 + R * (H * 2 + K * 8))
        self._set_u32(g.peer_req_arrive_flag(0), self.use_of(0))
        self._set_u32(g.peer_part_consumed_flag(1), 0)
        rows_max = max(self.rows)
        self.partial = self._alloc(rows_max * H * (2 if self.src_bf16 else 4), torch.int32)
        tx = OrderTxC()
        tx.src, tx.ids, tx.w = self.partial.data_ptr(), None, None
        tx.credit[0], tx.credit[1] = ow + g.peer_part_consumed_flag(1), None
        tx.state, tx.stats, tx.deadline_ns, tx.n_credit = self.state.data_ptr(), self.tx_stats.data_ptr(), self.deadline_ns, 1
        tx.kind, tx.mode, tx.salt, tx.hidden, tx.topk, tx.n_experts = KIND_PARTIAL, self.mode, SALT_UP + seat, H, K, PROBE_EXPERTS
        rx = OrderRxC()
        rx.slot[0], rx.flag[0] = ow + g.peer_req_slot(0), ow + g.peer_req_arrive_flag(0)
        rx.credit[0] = hw + g.host_part_arrive_flag(seat, 1)
        rx.salt[0] = SALT_DOWN
        rx.state, rx.stats, rx.deadline_ns = self.state.data_ptr(), self.rx_stats.data_ptr(), self.deadline_ns
        rx.layers_per_round, rx.max_uses_per_window, rx.counter_base = g.layers_per_round, g.max_uses_per_window, int(self.pep.counter_base)
        rx.layer, rx.kind, rx.mode, rx.hidden, rx.topk, rx.n_experts, rx.lanes = self.layer, KIND_REQUEST, 0, H, K, PROBE_EXPERTS, 1
        rx.hdr1 = HDR_PROBE if self.n != 2 else 0  # formhp-v100-1106: the N-partner host flags its probe requests
        self.tx, self.rx = tx, rx
        grid = self.peer_grid
        if grid is None:
            grid = pg.peer_put_grid_enabled() and self.lib is not None and bool(pg.set_putgrid_argtypes(self.lib))
        self._grid = bool(grid)
        gctl = self._alloc(8 * pg.PUTGRID_ABI[2], torch.int64) if self._grid else None
        self.peer_args = dict(grid_ctl=gctl.data_ptr() if gctl is not None else None, grid_blocks=0)
        self.put_form = "one-block"
        self._fin()

    def _fin(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    # -- run ------------------------------------------------------------------------------------------------------------
    def _launch(self, launcher: Any, sizes: Sequence[int], rounds: int) -> List[str]:
        from flliper.srt import formhp_peer_graph as pg

        r0, forms = 1, []
        for rows in sizes:
            self.tx.rows = self.rx.rows = int(rows)
            if self.is_host:
                launcher.host_run(self, rows, r0, rounds)
                forms.append(self.put_form)
            else:
                blocks = pg.putgrid_blocks(rows, self.H, self.part_bytes, self.src_bf16) if self._grid else 0
                self.peer_args["grid_blocks"] = int(blocks)
                launcher.peer_run(self, rows, r0, rounds)
                forms.append(f"grid{blocks}" if blocks else "one-block")
            r0 += rounds
        return forms

    def warm(self, launcher: Any) -> None:
        """One DRAINED launch of every kernel the probe uses (ABORT preset: no kernel stores anything anywhere, the grid counters come back
        to zero), before any of them spins: under CUDA lazy loading the first launch of a kernel can wait for a spinning kernel of the same
        context (barlink-visibility-1023 section 9, B try 0). Then state and counters are zeroed again."""
        self.state[1] = 1
        self._launch(launcher, self.rows, 1)
        launcher.sync()
        self.state.zero_()
        self.tx_stats.zero_()
        self.rx_stats.zero_()
        self._fin()

    def run(self, launcher: Any) -> Dict[str, Any]:
        """Launch every round of every row size, wait, read the counters. The rounds are numbered 1.. across the sizes (one ROUND word)."""
        t0 = time.perf_counter()
        with BusLoad(self.dev) as load:
            forms = self._launch(launcher, self.rows, self.rounds)
            launcher.sync()
        if load.why:
            logger.warning("%s rank %d: no load on the bus beside the rounds: %s", MARK, self.rank, load.why)
        ext: Dict[int, Any] = {}
        if self.is_host and self.external:
            ext = self.end_external(launcher, self.rounds * len(self.rows) + 1)
        dur = time.perf_counter() - t0
        self.put_form = ",".join(dict.fromkeys(forms))
        tx = [int(v) for v in self.tx_stats.cpu().tolist()]
        rx = [int(v) for v in self.rx_stats.cpu().tolist()]
        lanes = self.n if self.is_host else 1
        return {"rank": self.rank, "ran": True, "dur_ms": dur * 1e3, "expected": self.rounds * len(self.rows), "put": self.put_form,
                "tx": dict(zip(STATS, tx[:len(STATS)])),
                "rx": [dict(zip(STATS, rx[k * STATS_WORDS: k * STATS_WORDS + len(STATS)])) for k in range(lanes)],
                "ext_rx": {int(k): v for k, v in ext.items()},
                "abort": int(self.state[1].item()), "readback_word": self.readback_word, "load_mib": load.mib}

    def end_external(self, launcher: Any, r_end: int) -> Dict[int, Any]:
        """formhp-v100-1106: the probe's END to every external seat (header [seq, PROBE | END, 1, 0] + its request flag of round ``r_end``),
        then its ack (the seat's slot-1 credit word in the host window reaches r_end: it restored its window flags), then its request-lane
        counters out of ITS window (external_stats_off). A seat that does not ack within the deadline is named (its down edge: no result)."""
        g = self.g
        seq = _u32(r_end * int(g.layers_per_round) + self.layer)
        out: Dict[int, Any] = {}
        for s in self.external:
            pw = int(self.xep.peer_win[s])
            launcher.poke(pw + g.peer_req_slot(0), (seq, HDR_PROBE | HDR_PROBE_END, 1, 0), pw + g.peer_req_arrive_flag(0), self.use_of(r_end))
        t0 = time.monotonic()
        for s in self.external:
            W, off = self._at(g.host_part_arrive_flag(s, 1) + self._home(s))
            while True:
                v = _u32(int(W[off: off + 4].view(torch.int32).item()))
                if ((v - _u32(r_end)) & 0xFFFFFFFF) < 0x80000000:
                    break
                if time.monotonic() - t0 > max(1.0, self.deadline_ns * 4 / 1e9):
                    raise RuntimeError(f"external seat {s}: no END ack (credit word {v}, want {r_end})")
                time.sleep(0.0005)
            words = launcher.peek(int(self.xep.peer_win[s]) + external_stats_off(g), STATS_WORDS)
            out[s] = dict(zip(STATS, words[:len(STATS)]))
        return out


# ---------------------------------------------------------------------------------------------------------------------------
# the decision (rank 0) -- pure, unit-tested
# ---------------------------------------------------------------------------------------------------------------------------
def _edge_check(st: Optional[Mapping[str, int]], expected: int) -> Tuple[bool, str]:
    if st is None:
        return False, "no result"
    if int(st.get("bad", 0)):
        return False, (f"{st['bad']} bad round(s), first round {st.get('first_round')} 16-B word "
                       f"{'header' if int(st.get('first_word', 0)) == 0xFFFFFFFF else st.get('first_word')} "
                       f"(words wrong {st.get('words_bad')}, late {st.get('late')}, persistent {st.get('persist')}, header {st.get('hdr_bad')})")
    if int(st.get("timeout", 0)):
        return False, f"flag not seen within the deadline ({st['timeout']} wait(s); ok {st.get('ok')} of {expected})"
    if int(st.get("ok", 0)) != int(expected):
        return False, f"incomplete: ok {st.get('ok')} of {expected} (skipped {st.get('skipped')} after an abort on this card)"
    return True, "ok"


def decide(ready: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]], host_rank: int, peers: Sequence[int],
           external: Sequence[int] = ()) -> Dict[str, Any]:
    """Rank 0's verdict from every rank's gather-A record (``ready``, card facts) and gather-B result. ``down[s]`` / ``up[s]`` = that edge
    needs the read-back back. A probe that did not run on every rank decides nothing: every edge UNTESTED -> read-back on all edges.
    formhp-v100-1106: ``external`` seats are not ranks of the gathers -- their request-lane counters come from the host's result
    (``ext_rx``, read out of their windows after the END)."""
    ext = {int(x) for x in external}
    n = len(peers)
    names = {int(r.get("rank", i)): short_name(r.get("facts") or {}) for i, r in enumerate(ready)}
    host = names.get(host_rank, "host")
    edges = {("down", s): f"{host}->{names.get(p, f'seat{s}')}" for s, p in enumerate(peers)}
    edges.update({("up", s): f"{names.get(p, f'seat{s}')}->{host}" for s, p in enumerate(peers)})
    by_rank = {int(r.get("rank", i)): r for i, r in enumerate(results)}
    not_ready = [f"rank {int(r.get('rank', i))}: {r.get('err')}" for i, r in enumerate(ready) if not r.get("ready")]
    not_ran = [f"rank {k}: {v.get('err') or 'did not run'}" for k, v in sorted(by_rank.items()) if not v.get("ran")]
    out: Dict[str, Any] = {"down": [True] * n, "up": [True] * n, "edges": {}, "why": {}}
    if not_ready or not_ran or any(p not in by_rank for p in (host_rank, *(q for s, q in enumerate(peers) if s not in ext))):
        out["status"] = "UNTESTED"
        why = "; ".join(not_ready + not_ran) or "a rank is missing"
        for (d, s), name in edges.items():
            out["edges"][f"{d}{s}"] = name
            out["why"][f"{d}{s}"] = why
        return out
    hres = by_rank[host_rank]
    exp = int(hres.get("expected", 0))
    ext_rx = hres.get("ext_rx") or {}
    for s, p in enumerate(peers):
        if s in ext:  # an external seat: its request-lane counters, read by the host out of its window
            ok_d, why_d = _edge_check(ext_rx.get(s), exp)
        else:
            pres = by_rank[p]
            ok_d, why_d = _edge_check((pres.get("rx") or [None])[0], int(pres.get("expected", exp)))
        ok_u, why_u = _edge_check(((hres.get("rx") or []) + [None] * n)[s], exp)
        out["down"][s], out["up"][s] = (not ok_d), (not ok_u)
        out["edges"][f"down{s}"], out["edges"][f"up{s}"] = edges[("down", s)], edges[("up", s)]
        out["why"][f"down{s}"], out["why"][f"up{s}"] = why_d, why_u
    out["status"] = "PASSED" if not any(out["down"] + out["up"]) else "FAILED"
    out["transfers_per_edge"] = exp
    out["bound95"] = bound95(exp)
    out["dur_ms"] = max(float(r.get("dur_ms", 0.0)) for r in by_rank.values())
    out["put"] = {k: v.get("put") for k, v in by_rank.items()}
    out["load_mib"] = {k: int(v.get("load_mib") or 0) for k, v in by_rank.items()}
    out["stats"] = {f"down{s}": (ext_rx.get(s) or {}) if s in ext else (by_rank[p].get("rx") or [{}])[0] for s, p in enumerate(peers)}
    out["stats"].update({f"up{s}": ((hres.get("rx") or []) + [{}] * n)[s] for s in range(n)})
    if ext:
        out["external"] = sorted(ext)
    return out


def verdict_line(v: Mapping[str, Any], facts: Mapping[int, Mapping[str, Any]], *, rounds: int, rows: Sequence[int], fence_once: bool) -> str:
    """THE one FORMHP-PEER-ORDER line of rank 0: status, per edge (name, ok / bad / late / persistent / timeouts, longest wait, read-back),
    transfers per edge, the 95 % bound per put, duration, put forms, and per card DevCtl / RO / WRITES_ORDERING."""
    parts = [f"{MARK} {v.get('status')}"]
    if v.get("status") in ("PASSED", "FAILED"):
        n = int(v.get("transfers_per_edge", 0))
        parts.append(f"transfers_per_edge={n} (rows {'/'.join(map(str, rows))} x {rounds} rounds) bound95_per_put={bound95(n):.1e} "
                     f"dur_ms={float(v.get('dur_ms', 0.0)):.0f} fence_once={int(fence_once)} readback_probed=0 "
                     f"put={','.join(f'r{k}:{p}' for k, p in sorted((v.get('put') or {}).items()))}")
        parts.append("bus_load_gib=" + (",".join(f"r{k}:{m / 1024.0:.1f}" for k, m in sorted((v.get("load_mib") or {}).items())) or "none"))
    n = max(2, len(v.get("down") or ()))
    for key in [f"down{s}" for s in range(n)] + [f"up{s}" for s in range(n)]:
        d, s = key[:-1], int(key[-1])
        rb = int(bool((list(v.get(d) or []) + [True] * n)[s]))
        st = (v.get("stats") or {}).get(key) or {}
        tail = (f" ok={st.get('ok', 0)} bad={st.get('bad', 0)} late={st.get('late', 0)} persist={st.get('persist', 0)} "
                f"timeout={st.get('timeout', 0)} wait_max_us={int(st.get('wait_max_ns', 0)) / 1e3:.0f}") if st else ""
        parts.append(f"| {key} {(v.get('edges') or {}).get(key, '?')} readback={rb}{tail}")
    parts.append("| cards " + " ; ".join(f"r{k} {facts_text(f)}" for k, f in sorted(facts.items())))
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-v100-1106: external partners (outside the TP world, e.g. a V100 under its own driver) in the order probe
# ---------------------------------------------------------------------------------------------------------------------------
#: how many partners join outside the TP world (formhp_topology's knob; they are the highest seats: ranks above the TP world)
EXTERNAL_PEERS_ENV = "FLLIPER_FORMHP_EXTERNAL_PEERS"
#: probe with external partners: auto (default: every external partner card says probe_flag) / 1 (force) / 0 (never: UNPROBED)
EXTERNAL_PROBE_ENV = "FLLIPER_FORMHP_PEER_ORDER_EXTERNAL"


def external_seats(n: int, env: Optional[Mapping[str, str]] = None) -> Optional[Tuple[int, ...]]:
    """The seats of the external partners: the last ``FLLIPER_FORMHP_EXTERNAL_PEERS`` of ``n`` ("0" = none, every partner is a TP rank);
    None = the knob is not set (or not a number): with N != 2 partners nobody can say who answers the gathers -- no probe."""
    e = os.environ if env is None else env
    raw = str(e.get(EXTERNAL_PEERS_ENV, "") or "").strip()
    try:
        k = int(raw)
    except ValueError:
        return None
    k = max(0, min(int(n), k))
    return tuple(range(int(n) - k, int(n)))


def external_probe_ready(n: int, ext: Optional[Sequence[int]], capable: Optional[Sequence[bool]] = None,
                         env: Optional[Mapping[str, str]] = None) -> Tuple[bool, str]:
    """(probe, why): an N-partner world probes when every external seat answers flagged requests. ``capable`` = per external seat (the
    handshake's word); without it the partner cards decide (formhp_topology.PeerCard ``probe_flag``, absent = False). Switch
    FLLIPER_FORMHP_PEER_ORDER_EXTERNAL: auto / 1 / 0."""
    e = os.environ if env is None else env
    mode = str(e.get(EXTERNAL_PROBE_ENV, "auto") or "auto").strip().lower()
    if ext is None:
        return False, (f"{n} partners and {EXTERNAL_PEERS_ENV} unset: which partners are external (no gather, a live request window) is "
                       "unknown")
    if not ext:
        return True, "no external partner"
    if mode in ("0", "off", "false", "no"):
        return False, f"{n} partners, external seats {list(ext)}: {EXTERNAL_PROBE_ENV}=0"
    if mode in ("1", "on", "true", "yes"):
        return True, f"{EXTERNAL_PROBE_ENV}=1"
    if capable is None:
        try:
            from flliper.srt import formhp_topology as topo

            cards = topo.peer_cards_from_env(int(n))
            capable = [bool(getattr(cards[s], "probe_flag", False)) for s in ext]
        except Exception as exc:  # noqa: BLE001 -- no cards: unknown = cannot answer
            return False, f"{n} partners, external seats {list(ext)}: no partner card says probe_flag ({type(exc).__name__}: {exc})"
    missing = [s for s, c in zip(ext, capable) if not c]
    if missing:
        return False, (f"{n} partners: external seat(s) {missing} cannot answer the flagged probe requests (probe_flag not set) -- their "
                       "live request window would read the probe as real rounds")
    return True, f"external seats {list(ext)} answer the probe (probe_flag)"


def external_mode(g: Any, tp_mode: Optional[int] = None) -> int:
    """The put form an external seat answers in: the TP partners' (when known) -- else bf16 source, the geometry's wire."""
    if tp_mode is not None:
        return int(tp_mode)
    return SRC_BF16 | (WIRE_F32 if int(g.partial_dtype(1, 1).itemsize) == 4 else 0)


def external_stats_off(g: Any) -> int:
    """Where an external seat keeps its request-lane counters (STATS_WORDS u64, in ITS window): request slot 1 (the decode window uses
    slot 0; the host reads them after the END through its mapping of that window)."""
    return int(g.peer_req_slot(1))


def serve_external_probe(port: Any, *, layers_per_round: int, counter_base: int, max_uses_per_window: int, deadline_s: float = 5.0,
                         poll_s: float = 0.0) -> Dict[str, Any]:
    """The external partner's answer to an N-partner probe (formhp_v100_peer: called when its armed wait finds a request header with
    HDR_PROBE in word 1). One probe round = the TP partner's three steps on its own card, rounds = the host's: verify the request lane
    (counters into its window at external_stats_off), prep its partial (pattern of SALT_UP + seat), put it into the host window --
    ``port.run_round(r, rows)``. Then wait for the next request; a header with HDR_PROBE | HDR_PROBE_END ends it: restore the window
    flags (``port.restore()``) and ack (``port.ack(r_end)``: the slot-1 credit word in the host window). Computes nothing.

    ``port``: header() -> (seq, word1, n_chunks, rows); flag() -> the request-arrival flag of slot 0; zero_stats(); run_round(r, rows);
    restore(); ack(r). Returns {"rounds": .., "end": r_end}; raises on a deadline (the host then names the seat: no END ack)."""
    L, layer = int(layers_per_round), int(layers_per_round) - 1

    def use_of(r: int) -> int:
        return _u32(int(counter_base) + (int(r) * L + layer) * int(max_uses_per_window) + 1)

    port.zero_stats()
    n_rounds = 0
    while True:
        seq, w1, _n, rows = (int(x) for x in port.header())
        if not (w1 & HDR_PROBE):
            raise RuntimeError(f"request header word 1 {w1:#x} carries no HDR_PROBE (seq {seq}): not a probe round")
        r = (_u32(seq - layer)) // L
        if w1 & HDR_PROBE_END:
            port.restore()
            port.ack(r)
            return {"rounds": n_rounds, "end": r}
        port.run_round(r, rows)
        n_rounds += 1
        want, t0 = use_of(r + 1), time.monotonic()
        while ((_u32(port.flag()) - want) & 0xFFFFFFFF) >= 0x80000000:
            if time.monotonic() - t0 > float(deadline_s):
                raise RuntimeError(f"probe round {r + 1}: no request within {deadline_s} s (the host's probe died)")
            if poll_s:
                time.sleep(poll_s)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-v100-1106: what the read-back costs a round (FORMHP-READBACK-COST)
# ---------------------------------------------------------------------------------------------------------------------------
READBACK_COST_MARK = "FORMHP-READBACK-COST"
#: est. ms per round from which a probe pays (~192 puts x 1-2 us; from 0.3 ms per round a probe is needed)
READBACK_COST_PROBE_MS = 0.3
#: a read-back assumed when it could not be measured (PEERGRAPH readback_us 1-2 on the 3080s)
READBACK_US_ASSUMED = 1.5


def measure_readback_us(ex: Any, launcher: Any, *, reads: int = 64) -> Optional[List[float]]:
    """us per non-posted 4-B read of each seat's request slot from the host (the put kernels' read-back fence; reads only), measured by
    ``launcher.readback_time``; None when the launcher cannot (no CUDA, an older library)."""
    if launcher is None or not hasattr(launcher, "readback_time"):
        return None
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    state = torch.zeros(8, dtype=torch.int64, device=getattr(getattr(launcher, "s_tx", None), "device", "cpu"))
    xep = ops.xchg_endpoint(ex, int(state.data_ptr()), readback=False)
    if not isinstance(xep, ops.XchgEndpointNC):  # two partners: the same fields as an N endpoint of two seats (only read here)
        n = ops.XchgEndpointNC()
        for f, _ in ops.XchgEndpointC._fields_:
            v = getattr(xep, f)
            if f in ("peer_win", "host_part_flag_off", "host_part_slot_off"):
                for s in range(2):
                    getattr(n, f)[s] = v[s]
            else:
                setattr(n, f, v)
        n.n_peers = 2
        xep = n
    ns = launcher.readback_time(xep, int(reads))
    return [float(v) / 1e3 / max(1, int(reads)) for v in ns]


def readback_cost(verdict: Mapping[str, Any], n: int, layers_per_round: int, us: Optional[Sequence[float]]) -> Dict[str, Any]:
    """Per decode round: the host's request puts with a read-back (layers x seats whose down edge keeps it) and the partners' partial puts
    with one (layers x up edges), and the time they add: the put tail does a put's read-backs side by side, so a layer costs the SLOWEST
    read-back of its edges (host side; the partial puts are timed with the same seat's link, a read across the same switch)."""
    L = int(layers_per_round)
    down = [bool(x) for x in (list(verdict.get("down") or []) + [True] * n)[:n]]
    up = [bool(x) for x in (list(verdict.get("up") or []) + [True] * n)[:n]]
    measured = us is not None and len(us) >= n
    u = [float(x) for x in us[:n]] if measured else [READBACK_US_ASSUMED] * n
    host_us = max([u[s] for s in range(n) if down[s]], default=0.0)
    peer_us = max([u[s] for s in range(n) if up[s]], default=0.0)
    est_ms = L * (host_us + peer_us) / 1e3
    return {"host_puts": L * sum(down), "partial_puts": L * sum(up), "puts": L * (sum(down) + sum(up)), "us_per_seat": u,
            "measured": bool(measured), "est_ms_per_round": est_ms, "probe_needed": est_ms >= READBACK_COST_PROBE_MS}


def log_readback_cost(verdict: Mapping[str, Any], ex: Any, *, launcher: Any = None, lib: Any = None, device: Any = None) -> Optional[Dict[str, Any]]:
    """Host rank: one FORMHP-READBACK-COST line per boot -- the read-back puts of EVERY decode round (static: the verdict fixes them for the
    boot) and their time from a measured read-back per seat; stored in the verdict (``cost``). Never raises."""
    try:
        return _log_readback_cost(verdict, ex, launcher=launcher, lib=lib, device=device)
    except Exception as exc:  # noqa: BLE001 -- an instrument never stops the boot
        logger.warning("%s not computed (%s: %s)", READBACK_COST_MARK, type(exc).__name__, exc)
        return None


def _log_readback_cost(verdict: Mapping[str, Any], ex: Any, *, launcher: Any, lib: Any, device: Any) -> Dict[str, Any]:
    g = ex.geometry
    n = len(tuple(g.peers))
    us = None
    try:
        if launcher is None and device is not None and torch.device(device).type == "cuda":
            if lib is None:
                from flliper.srt.layers.moe.formhp_graph_ops import graph_lib

                lib = graph_lib()
            launcher = CudaOrderLauncher(lib, device)
        us = measure_readback_us(ex, launcher)
    except Exception as exc:  # noqa: BLE001 -- the line says "assumed"
        logger.info("%s read-back timing unavailable (%s: %s): %.1f us assumed per read-back", READBACK_COST_MARK, type(exc).__name__, exc,
                    READBACK_US_ASSUMED)
    c = readback_cost(verdict, n, int(g.layers_per_round), us)
    try:
        if isinstance(verdict, dict):
            verdict["cost"] = c
        with _LOCK:
            if _VERDICT is not None:
                _VERDICT["cost"] = c
    except Exception:  # noqa: BLE001
        pass
    seats = " ".join(f"seat{s}={c['us_per_seat'][s]:.2f}" for s in range(n))
    (logger.warning if c["probe_needed"] else logger.info)(
        "%s status=%s per round: puts_with_readback=%d (host request %d = %d layers x %d edges, partial %d) us_per_readback(%s) %s "
        "est_ms_per_round=%.3f threshold_ms=%.1f -> %s", READBACK_COST_MARK, verdict.get("status"), c["puts"], c["host_puts"],
        int(g.layers_per_round), c["host_puts"] // max(1, int(g.layers_per_round)), c["partial_puts"], "measured" if c["measured"] else "assumed",
        seats, c["est_ms_per_round"], READBACK_COST_PROBE_MS,
        "a probe pays (it would drop these read-backs)" if c["probe_needed"] else "below the threshold")
    return c


# ---------------------------------------------------------------------------------------------------------------------------
# the boot entry point
# ---------------------------------------------------------------------------------------------------------------------------
def probe_rows(max_rows: int) -> Tuple[int, ...]:
    """bs1 (8 rows ~41 KB request) and the max decode rows (bs6: 48 rows ~250 KB) -- the production sizes."""
    return tuple(sorted({min(8, int(max_rows)), int(max_rows)}))


def run_boot_probe(ex: Any, *, gather: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]], device: Any, src_bf16: bool = False,
                   lib: Any = None, launcher: Any = None, facts: Optional[Mapping[str, Any]] = None,
                   host_grid: Optional[bool] = None, peer_grid: Optional[bool] = None,
                   external_probe: Optional[Sequence[bool]] = None) -> Optional[Dict[str, Any]]:
    """Run this rank's half, agree, apply. Never raises for a local failure (named; the verdict then keeps the read-back on every edge);
    calls ``gather`` exactly three times when the probe is switched on (the same on every rank: one env, one geometry)."""
    from flliper.srt.layers.moe.formhp_graph_ops import kernel_fence_once_on, kernel_no_readback_on

    g = ex.geometry
    rank, host_rank, peers = int(ex.rank), int(g.host_rank), tuple(sorted(g.peers))
    n = len(peers)
    my_facts = dict(facts) if facts is not None else card_facts(device)
    if not probe_enabled():
        set_verdict({"status": "OFF", "down": [False] * n, "up": [False] * n})
        logger.warning("%s OFF rank %d (FLLIPER_FORMHP_PEER_ORDER=0): the captured puts run %s UNTESTED on this boot | card %s", MARK, rank,
                       "WITHOUT the read-back" if kernel_no_readback_on() else "with the read-back", facts_text(my_facts))
        return get_verdict()
    if not kernel_no_readback_on():
        set_verdict({"status": "SKIPPED", "down": [False] * n, "up": [False] * n})
        logger.info("%s SKIPPED rank %d: FLLIPER_FORMHP_KERNEL_NO_READBACK=0 -- every captured put keeps its read-back | card %s", MARK, rank,
                    facts_text(my_facts))
        return get_verdict()
    ext_or_none = external_seats(n) if n != 2 else ()
    ext: Tuple[int, ...] = tuple(ext_or_none or ())
    if n != 2:
        # formhp-v100-1106: an N-partner world probes only when EVERY external partner (a V100 under its own driver: not a rank of the
        # gathers) answers the flagged probe requests (serve_external_probe) -- otherwise the probe's puts would land in a live request
        # window that reads them as real. Decided identically on every rank (env + geometry), no gather.
        ok, why = external_probe_ready(n, ext_or_none, external_probe)
        if not ok:
            set_verdict({"status": "UNPROBED", "down": [True] * n, "up": [True] * n, "why": {"all": why}})
            logger.warning("%s UNPROBED rank %d: %s -> read-back ON on every edge of this boot | card %s", MARK, rank, why,
                           facts_text(my_facts))
            if rank == host_rank:
                log_readback_cost(get_verdict(), ex, launcher=launcher, lib=lib, device=device)
            return get_verdict()
    rounds, deadline = probe_rounds(), probe_deadline_ns()
    rows = probe_rows(int(g.max_decode_rows))
    probe: Optional[OrderProbe] = None
    err = None
    try:
        if lib is None:
            from flliper.srt.layers.moe.formhp_graph_ops import graph_lib

            lib = graph_lib()
        probe = OrderProbe(ex, device, rows=rows, rounds=rounds, deadline_ns=deadline, src_bf16=src_bf16, lib=lib, host_grid=host_grid,
                           peer_grid=peer_grid, external=ext)
        if launcher is None:
            launcher = CudaOrderLauncher(lib, device)
        probe.warm(launcher)
    except Exception as e:  # noqa: BLE001 -- named in gather A; the verdict then keeps the read-back
        err = f"{type(e).__name__}: {e}"
        logger.warning("%s rank %d: the probe could not be prepared (%s)", MARK, rank, err)
    rec = {"rank": rank, "ready": err is None, "err": err, "facts": my_facts, "mode": probe.mode if probe is not None else None}
    res: Dict[str, Any] = {"rank": rank, "ran": False}
    try:
        A = list(gather(rec))  # also the barrier: every rank's flag / credit words are initialised before any put
        if all(a.get("ready") for a in A) and probe is not None:
            try:
                if probe.is_host:
                    modes = {int(a["rank"]): a.get("mode") for a in A}
                    probe.set_peer_modes([external_mode(g, modes.get(peers[0])) if s in ext else modes[p] for s, p in enumerate(peers)])
                res = probe.run(launcher)
            except Exception as e:  # noqa: BLE001
                res = {"rank": rank, "ran": False, "err": f"{type(e).__name__}: {e}"}
                logger.warning("%s rank %d: the probe failed to run (%s)", MARK, rank, res["err"])
        B = list(gather(res))
        if probe is not None:
            probe.restore()  # every rank's GPU work is done (gather B follows each rank's stream sync)
            probe = None
        v = decide(A, B, host_rank, peers, external=ext) if rank == host_rank else None
        C = list(gather({"rank": rank, "verdict": v}))
        verdict = next(c["verdict"] for c in C if int(c.get("rank", -1)) == host_rank)
    except Exception as e:  # noqa: BLE001 -- a collective failed: this rank keeps the read-back on every edge, named
        verdict = {"status": "UNTESTED", "down": [True] * n, "up": [True] * n, "why": {"all": f"{type(e).__name__}: {e}"}}
        logger.error("%s rank %d: the agreement failed (%s): read-back ON on every edge of this rank", MARK, rank, verdict["why"]["all"])
        A = [rec]
    finally:
        if probe is not None:
            try:
                probe.restore()
            except Exception:  # noqa: BLE001
                logger.exception("%s rank %d: window restore failed", MARK, rank)
    set_verdict(verdict)
    if rank == host_rank:
        facts_by = {int(a.get("rank", i)): (a.get("facts") or {}) for i, a in enumerate(A)}
        line = verdict_line(verdict, facts_by, rounds=rounds, rows=rows, fence_once=kernel_fence_once_on())
        (logger.info if verdict.get("status") == "PASSED" else logger.warning)("%s", line)
        for key, why in sorted((verdict.get("why") or {}).items()):
            d = key[:-1]
            if why != "ok" and d in ("down", "up"):
                logger.warning("%s FAILED edge %s %s: %s -> read-back ON for exactly this edge (the other edges keep the put without it; "
                               "FLLIPER_FORMHP_PEER_ORDER=0 = no probe)", MARK, key, (verdict.get("edges") or {}).get(key, "?"), why)
        log_readback_cost(verdict, ex, launcher=launcher, lib=lib, device=device)
    else:
        seat = int(g.seat_of(rank))
        logger.info("%s rank %d seat %d: %s, the partial edge applies readback=%d (rank %d's verdict) | card %s", MARK, rank, seat,
                    verdict.get("status"), int(bool(verdict.get("up", [True, True])[seat])), host_rank, facts_text(my_facts))
    return verdict
