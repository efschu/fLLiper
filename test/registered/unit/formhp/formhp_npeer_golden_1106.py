# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5): the N=2 snapshot of the Form B partner layout -- exchange window offsets, tier codes, seat table,
summing order, placement and per-layer slot plan -- as ONE pure function of the code under test.

Only APIs that already existed at 66c040cd3 (the line HEAD the N-peer work starts from) are called, so the very same function
ran on 66c040cd3 and its output is frozen in ``test_formhp_npeer_v100_1106.GOLDEN_66C040CD3``. The test re-runs it on the
current tree and compares key for key: N=2 must stay byte-identical (a 2-peer layout change is a defect only when it
changes what two 3080s do today).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Sequence

import numpy as np
import torch


def _h(*arrays: Any) -> str:
    m = hashlib.sha256()
    for a in arrays:
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().contiguous().numpy()
        a = np.ascontiguousarray(a)
        m.update(str(a.dtype).encode())
        m.update(str(a.shape).encode())
        m.update(a.tobytes())
    return m.hexdigest()[:24]


def _geometry_offsets(**kw: Any) -> Dict[str, Any]:
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=1)
    base.update(kw)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes) + 4096
    g = FormhpExchangeGeometry(**base)
    D = g.buffer_depth
    out: Dict[str, Any] = {
        "host_flag_bytes": g.host_flag_bytes, "peer_flag_bytes": g.peer_flag_bytes,
        "required_host": g.required_host_window_bytes, "required_peer": g.required_peer_window_bytes,
        "req_chunk_bytes": g.req_chunk_bytes, "part_chunk_bytes": g.part_chunk_bytes, "stride_rows": g.stride_rows,
        "host_req_consumed": [g.host_req_consumed_flag(s) for s in range(D)],
        "host_part_arrive": [[g.host_part_arrive_flag(seat, s) for s in range(D)] for seat in range(2)],
        "host_part_slot": [[g.host_part_slot(seat, s) for s in range(D)] for seat in range(2)],
        "peer_req_arrive": [g.peer_req_arrive_flag(s) for s in range(D)],
        "peer_part_consumed": [g.peer_part_consumed_flag(s) for s in range(D)],
        "peer_req_slot": [g.peer_req_slot(s) for s in range(D)],
        "pull_base": g.pull_base, "pull_slot_bytes": g.pull_slot_bytes, "pull_depth": g.pull_depth,
        "peer_out_consumed": [g.peer_out_consumed_flag(s) for s in range(max(1, g.pull_depth))],
        "peer_out_slot": [g.peer_out_slot(s) for s in range(max(1, g.pull_depth))],
        "seat_of": [g.seat_of(1), g.seat_of(2)], "world": g.world,
        "slot_use": [g.slot_use(r, l, k) for r, l, k in ((0, 0, 0), (3, 47, 5), (1000, 7, 63))],
        "layout_violation": g.layout_violation(),
    }
    return out


def _sum_order_hash() -> str:
    """One prefill window of 3 chunks over a fake fabric; the host total's bytes (host first, then the peers by ascending
    seat, chunk by chunk). The peers deliver in REVERSE seat order: the order of the sum must not follow the arrival."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks

    hidden, top_k = 16, 2
    base = dict(host_rank=0, peers=(1, 2), hidden_size=hidden, top_k=top_k, dtype_bytes=2, max_decode_rows=3,
                prefill_sub_chunk_rows=3, buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)

    class Fabric:
        windows: Dict[int, torch.Tensor] = {}

    class T:
        def __init__(self, rank: int):
            self.rank = rank
            self._pending = None

        def stage(self, t):
            self._pending = t

        def put(self, dst, source_ptr, nbytes, offset=0):
            Fabric.windows[dst][offset: offset + nbytes] = self._pending

        def set_flag(self, dst, offset, value):
            Fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

        def read_flag(self, offset):
            return int(Fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())

    Fabric.windows = {}
    ex = {}
    for r in (0, 1, 2):
        ex[r] = FormhpExchangeV2(T(r), g, r, dtype=torch.bfloat16)
        Fabric.windows[r] = ex[r].window
    gen = torch.Generator().manual_seed(1106)
    rows = 7
    h = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, top_k, generator=gen)
    plan = plan_chunks(rows, 3)
    host_partial = torch.randn(rows, hidden, generator=gen, dtype=torch.float32) * 1e3
    total = host_partial.clone()
    for k, (s, c) in enumerate(plan):
        for peer in (1, 2):
            ex[0].place_request_chunk(peer, h[s: s + c], ids[s: s + c], w[s: s + c], 5, 3, k, plan.n_chunks, deadline_s=5.0)
        if k == 2:
            ex[0].collect_chunk(5, 3, 0, plan, total, deadline_s=5.0)
        for peer in (2, 1):
            hr, _ir, _wr, _n = ex[peer].await_request(5, 3, k, deadline_s=5.0)
            part = hr.to(torch.float32) * (1.0 / 3.0 + peer) + torch.randn(c, hidden, generator=gen) * 1e-3
            ex[peer].send_partial(part, 5, 3, k, plan.n_chunks, deadline_s=5.0)
    for k in (1, 2):
        ex[0].collect_chunk(5, 3, k, plan, total, deadline_s=5.0)
    return _h(total)


def _heat(L: int, E: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lam = rng.pareto(1.2, size=(L, E)) + 1e-3
    return np.floor(lam / lam.sum(axis=1, keepdims=True) * 4096 * 10 * 50).astype(np.float64)


def _placement() -> Dict[str, Any]:
    from flliper.srt import formhp_layer_slots as ls
    from flliper.srt import formhp_placement as fp

    L, E = 12, 128
    heat = _heat(L, E, 7)
    out: Dict[str, Any] = {}
    cap = {fp.TIER_HOST: 30, fp.TIER_PEER1: 34, fp.TIER_PEER2: 33}
    t = fp.deal_placement(heat, cap, E, L, heat_source="golden")
    out["uniform"] = _h(t.tier_of, t.slot_of, t.cpu_row)
    out["uniform_counts"] = {int(k): int(v) for k, v in t.tier_counts().items()}
    units = {fp.TIER_HOST: 30 * L, fp.TIER_PEER1: 34 * L, fp.TIER_PEER2: 33 * L}
    lk = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=cap, top_k=10, rows=(1, 8))
    out["lookup_counts"] = _h(*[np.asarray(lk.counts[k]) for k in sorted(lk.counts)])
    costs = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="golden", rows=6)
    pl = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=cap, top_k=10, rows=(1, 8), costs=costs)
    out["window_counts"] = _h(*[np.asarray(pl.counts[k]) for k in sorted(pl.counts)])
    out["window_metrics"] = {k: round(float(v), 9) for k, v in sorted(pl.metrics.items())}
    peer_cost = {fp.TIER_PEER1: 5.65, fp.TIER_PEER2: 5.65}
    t2 = fp.deal_placement(heat, cap, E, L, heat_source="golden", layer_capacity=pl.layer_capacity(), peer_cost=peer_cost)
    out["per_layer"] = _h(t2.tier_of, t2.slot_of, t2.cpu_row)
    curves = -np.sort(-heat, axis=1)
    hh = np.asarray(pl.counts[fp.TIER_HOST])
    gg = E - np.asarray(pl.counts[fp.TIER_CPU])
    tm, crit = ls.window_times(curves, hh, gg, costs, n_peers=2, top_k=10)
    out["window_times"] = [round(float(x), 9) for x in tm]       # the numbers, not a digest of their bytes: the last digits are the processor's
    out["window_crit"] = {int(k): int(v) for k, v in crit.items()}
    lb = [1000 + 10 * (l % 3) for l in range(L)]
    cb = {fp.TIER_HOST: 30 * L * 1010, fp.TIER_PEER1: 34 * L * 1010, fp.TIER_PEER2: 33 * L * 1010}
    pb = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=cap, top_k=10, layer_bytes=lb, cap_bytes=cb)
    out["byte_counts"] = _h(*[np.asarray(pb.counts[k]) for k in sorted(pb.counts)])
    out["plan_lines"] = hashlib.sha256("\n".join(ls.plan_lines(pl)).encode()).hexdigest()[:24]
    return out


def _tier_map() -> Dict[str, Any]:
    from flliper.srt import formhp_placement as fp
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    L, E = 4, 32
    heat = _heat(L, E, 3)
    t = fp.deal_placement(heat, {fp.TIER_HOST: 6, fp.TIER_PEER1: 7, fp.TIER_PEER2: 7}, E, L, heat_source="golden")
    m = ExpertTierMap.from_placement(t, device="cpu")
    ids = torch.arange(E, dtype=torch.int64).reshape(8, 4)
    c = m.classify(2, ids)
    return {"mask_keys": sorted(int(k) for k in c.masks), "classify": _h(c.tier_of_ids, c.local_slot, c.cpu_row,
                                                                       *[c.masks[k] for k in sorted(c.masks)]),
            "capacities": {int(k): int(v) for k, v in m.tier_capacities().items()}}


def golden_snapshot() -> Dict[str, Any]:
    from flliper.srt import formhp_placement as fp

    return {
        "tier_codes": {"host": fp.TIER_HOST, "peer1": fp.TIER_PEER1, "peer2": fp.TIER_PEER2, "cpu": fp.TIER_CPU},
        "gpu_tiers": list(fp.GPU_TIERS),
        "tier_name": {int(k): v for k, v in sorted(fp.TIER_NAME.items())},
        "geo_d2_fp32": _geometry_offsets(),
        "geo_d4_ring": _geometry_offsets(buffer_depth=4, partial_slot_bytes=2, prefill_partial_bytes=2,
                                         decode_partial_bytes=2),
        "sum_order": _sum_order_hash(),
        "placement": _placement(),
        "tier_map": _tier_map(),
    }


# ======================================================================================================================
# formhp-v100-1106 (C++ side): the N = 2 snapshot of the CAPTURED exchange -- what the C++ round engine replays (CXXRUN / CXXLOOP
# record the window's launches as graph ops; CXXWARM's self-test compares an engine run with a Python run). Three parts, only APIs
# that existed at aba092c47 (the line HEAD the C++ N-peer change starts from), frozen in test_formhp_npeer_v100_1106.GOLDEN_XCHG_ABA092C47:
#   * endpoint bytes   ops.xchg_endpoint of two production geometries (fp32 / bf16 decode partials): the by-value kernel parameter
#   * launch ops       CudaGraphBackend over a recording library, every armed form (always-wait, tier-skip, put+door, grid put + tail):
#                      launcher name, order and every argument (structs as bytes, pointers as tensor+offset)
#   * kernel bytes     the legacy kernels over the host simulation (formhp_xchg_sim.cpp, the unmodified kernel bodies): put, wait_add,
#                      put_skip, wait_add_skip, putdoor, putgrid, tail, count -- digests of every window / total / state / control word
# ======================================================================================================================
_XGEO = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=48, prefill_sub_chunk_rows=2048,
             buffer_depth=2, layers_per_round=48)


class _FakeTransport:
    def __init__(self, peers):
        self.peers = tuple(peers)

    def graph_window_ptr(self, dst: int) -> int:
        return 0x7F0000000000 + int(dst) * 0x10000000

    def route_names(self):
        return {p: "bar1" for p in self.peers}


def fake_host_exchange(peers=(1, 2), **kw: Any) -> Any:
    """A host exchange as ``formhp_graph_ops.xchg_endpoint`` reads it: real geometry, fixed (fake) window pointers."""
    from types import SimpleNamespace

    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(_XGEO, peers=tuple(peers), window_bytes=1)
    base.update(kw)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes) + 4096
    g = FormhpExchangeGeometry(**base)
    win = SimpleNamespace(dtype=torch.uint8, data_ptr=lambda: 0x7E0000000000)
    return SimpleNamespace(geometry=g, is_host=True, exchange_mode="put", window=win, transport=_FakeTransport(peers),
                           _counter_base=0x12345, rank=0)


def _struct_hex(x: Any) -> str:
    import ctypes

    return ctypes.string_at(ctypes.addressof(x), ctypes.sizeof(x)).hex()


def door_spec(max_rows: int = 48, hidden: int = 2560, topk: int = 10, layers: int = 48) -> Dict[str, Any]:
    from flliper.srt.layers.moe import formhp_door as D

    return {"door": 0x7D0000000000, "mirrors": [0x7C0000000000 + 64 * i for i in range(3)], "geom": {"max_rows": max_rows, "hidden": hidden,
            "topk": topk, "nslot": int(D.C["FORMHP_DOOR_NSLOT"])}, "deadline_ns": 10**9, "layers_per_round": layers,
            "self": int(D.C["FORMHP_PARTICIPANT_HOST"]), "n_mirrors": 3, "probe_mask": int(D.C["FORMHP_DOOR_PROBE_MASK"]), "load_mode": 0,
            "claim_mode": int(D.C["FORMHP_CLAIM_LOADSTORE"])}


class RecLib:
    """A recording kernel library: every ``formhp_*`` call is logged as (name, args) and returns 0."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if not name.startswith("formhp_"):
            raise AttributeError(name)

        def rec(*args):
            self.calls.append((name, args))
            return 0

        return rec


def _norm_args(args, named) -> list:
    import ctypes

    out = []
    for a in args:
        if isinstance(a, ctypes.Structure):
            out.append("S:" + _struct_hex(a))
        elif isinstance(a, int):
            for nm, t in named:
                base = int(t.data_ptr())
                if base <= a < base + t.numel() * t.element_size():
                    out.append(f"P:{nm}+{a - base}")
                    break
            else:
                out.append(int(a))
        else:
            out.append(repr(a))
    return out


def backend_ops(peers=(1, 2), forms=("wait", "skip", "putdoor", "grid"), layers=(0, 1, 47), rows: int = 6) -> Dict[str, Any]:
    """The launches of one MoE layer sequence per armed form, as the window issues them (put side, then the collect side), recorded."""
    from flliper.srt.layers.moe import formhp_graph_ops as ops
    from flliper.srt.layers.moe import formhp_peer_order as po

    po.set_verdict(None)
    ex = fake_host_exchange(peers, decode_partial_bytes=2)
    H, K, L, E = 2560, 10, 48, 256
    g = torch.Generator().manual_seed(5)
    h = torch.randn(rows, H, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, E, (rows, K), generator=g, dtype=torch.int32)
    w = torch.rand(rows, K, generator=g)
    slots = torch.randint(-1, 4, (rows, K), generator=g, dtype=torch.int32)
    cw = torch.rand(rows, K, generator=g)
    total = torch.zeros(rows, H)
    out_b = torch.zeros(rows, H, dtype=torch.bfloat16)
    res: Dict[str, Any] = {}
    for form in forms:
        lib = RecLib()
        be = ops.CudaGraphBackend(ex, door_spec(), 0x5000, lib=lib, stream_fn=lambda: 0xCAFE)
        tier = torch.zeros(L, E, dtype=torch.uint8)
        cold = torch.zeros(L, dtype=torch.int64)
        seat = torch.zeros(int(getattr(be, "seat_ctl_words", ops.SEAT_CTL_WORDS)), dtype=torch.int64)
        dctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
        gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)
        if form != "wait":
            be.tier_skip, be._tier_of, be._cold, be.seat_ctl, be.door_ctl = True, tier, cold, seat, dctl
        if form in ("putdoor", "grid"):
            be.put_door, be.door_rows = True, True
        if form == "grid":
            be.put_grid, be.put_grid_keep, be.tail, be.grid_ctl = True, ops.put_grid_door_keep(), True, gctl
        for layer in layers:
            if form in ("putdoor", "grid"):
                be.put_door_submit(layer, h, ids, w, slots, cw)
            else:
                be.put_request(layer, h, ids, w)
                be.door_submit(layer, h, slots, cw)
            if form == "grid":
                be.window_tail(layer, total, slots, out_b)
            else:
                be.collect_peers(layer, total)
                if form == "putdoor":
                    be.door_collect_rows(layer, total, slots, out_b)
                else:
                    be.door_collect(layer, total)  # its response buffer is a fresh tensor: the call is kept by name, its args are not
        be.round_advance()
        named = [("h", h), ("ids", ids), ("w", w), ("slots", slots), ("cw", cw), ("total", total), ("out", out_b), ("tier", tier),
                 ("cold", cold), ("seat_ctl", seat), ("door_ctl", dctl), ("grid_ctl", gctl)]
        fresh = ("formhp_door_launch_wait_copy", "formhp_door_launch_wait_copy_skip")
        res[form] = {"names": [n for n, _ in lib.calls],
                     "args": _h(np.frombuffer(repr([_norm_args(a, named) for n, a in lib.calls if n not in fresh]).encode(), dtype=np.uint8))}
    res["xchg_ep_fp32"] = _struct_hex(ops.xchg_endpoint(fake_host_exchange(peers), 0x5000))
    res["xchg_ep_bf16"] = _struct_hex(ops.xchg_endpoint(fake_host_exchange(peers, decode_partial_bytes=2), 0x5000, trace=0x6000))
    return res


def build_sim(out_dir: str, defs: str = "") -> Any:
    """The exchange kernels over the host simulation, built from THIS tree's sources (formhp_csrc/Makefile SIM_SO)."""
    import ctypes
    import os
    import subprocess

    from flliper.srt.layers.moe import formhp_graph_ops as ops

    out = os.path.join(out_dir, "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", f"SIM_DEFS={defs}", out], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return ctypes.CDLL(out)


SIM_HID, SIM_TOPK, SIM_ROWS, SIM_LAYERS, SIM_E = 64, 4, 48, 4, 40


def sim_endpoints(part_bytes: int = 2, n_peers: int = 2) -> Any:
    """Host-simulation endpoints (the shapes of test_formhp_barput_1029): ``n_peers`` seats, partial slot s after slot s - 1."""
    from flliper.srt.layers.moe import formhp_door as D
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    if n_peers == 2:
        x = ops.XchgEndpointC()
    else:
        x = ops.XchgEndpointNC()
        x.n_peers = n_peers
    x.deadline_ns = 1_000_000_000
    x.layers_per_round, x.max_uses_per_window = SIM_LAYERS, 1
    x.peer_req_flag_off, x.peer_consumed_flag_off, x.peer_req_slot_off = 0, 16, 64
    slot = (64 + 16 + SIM_ROWS * SIM_HID * 4 + 15) // 16 * 16
    for s_ in range(n_peers):
        x.host_part_flag_off[s_] = 16 * s_
        x.host_part_slot_off[s_] = 64 * max(1, (16 * n_peers + 63) // 64) + s_ * slot
    x.counter_base, x.hidden, x.topk, x.readback, x.probe_mask, x.part_bytes = 5, SIM_HID, SIM_TOPK, 1, 0, part_bytes
    d = ops.DoorEndpointC()
    d.geom = ops.GeomC(SIM_ROWS, SIM_HID, SIM_TOPK, 2)
    d.deadline_ns, d.layers_per_round, d.self_, d.n_mirrors = 1_000_000_000, SIM_LAYERS, 0, 0
    d.probe_mask, d.load_mode, d.claim_mode = int(D.C["FORMHP_DOOR_PROBE_MASK"]), 0, 0
    return x, d


#: formhp_xchg_kernels.cu FORMHP_NO_H (FORMHP-ARRIVED): a seat that gets no h is told so in the h's first 16 bytes. At the snapshots' commit they stayed as they were, zeros here: the digests are taken with them put
#: back, so that they still say that nothing else has moved. ``NO_H_SEEN`` = how often the word stood there
NO_H, NO_H_SEEN = bytes.fromhex("01000180") * 4, [0]


def _no_h_out(windows: Sequence[torch.Tensor], at: int) -> None:
    for w in windows:
        head = w[at:at + len(NO_H)]
        if head.numpy().tobytes() == NO_H:
            NO_H_SEEN[0] += 1
            head.zero_()


def sim_kernel_digests(lib: Any) -> Dict[str, Any]:
    """The legacy (two-partner) kernels over the host simulation on seeded inputs: a digest of every byte they write."""
    import ctypes

    from flliper.srt.layers.moe import formhp_door as D
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
    X, Dp = ops.XchgEndpointC, ops.DoorEndpointC
    lib.formhp_sim_put.argtypes = [X, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_wait_add.argtypes = [X, vp, i32, i32, i32, i32]
    lib.formhp_sim_put_skip.argtypes = [X, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_sim_wait_add_skip.argtypes = [X, vp, i32, i32, i32, vp, i32]
    lib.formhp_sim_door_store_credit.argtypes = [Dp, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_door_wait_add_rows_x.argtypes = [Dp, i32, i32, vp, vp, vp, i32, i32, i32, vp, vp, i32]
    lib.formhp_sim_putgrid.argtypes = [X, Dp, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32]
    lib.formhp_sim_tail.argtypes = [X, Dp, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_putdoor_skip.argtypes = [X, Dp, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, i32, i32]
    lib.formhp_sim_count_selftest.argtypes = [vp, u32, vp, u32, vp, i32]
    wns = int(D.C["FORMHP_DSTATE_WAIT_NS"])
    out: Dict[str, Any] = {}

    def dig(ts) -> str:
        parts = []
        for t in ts:
            t = t.clone()
            if t.dtype == torch.int64 and t.numel() == int(D.C["FORMHP_DSTATE_WORDS"]):
                t[wns] = 0  # the measured wait time
            parts.append(t.view(torch.int16) if t.dtype == torch.bfloat16 else t)
        return _h(*parts)

    def alloc(n: int) -> torch.Tensor:
        return torch.zeros(int(n), dtype=torch.uint8)

    gen = torch.Generator().manual_seed(1106)
    for pb in (2, 4):
        x, d = sim_endpoints(pb)
        last = SIM_LAYERS - 1
        for threads in (64, 7):
            for rows in (1, 8, 48):
                for layer in (0, last):
                    h = torch.randn(rows, SIM_HID, generator=gen).to(torch.bfloat16)
                    ids = torch.randint(0, SIM_E, (rows, SIM_TOPK), generator=gen, dtype=torch.int32)
                    w = torch.rand(rows, SIM_TOPK, generator=gen)
                    tier = torch.randint(0, 4, (SIM_E,), generator=gen, dtype=torch.uint8)
                    dids = torch.randint(-1, SIM_E, (rows, SIM_TOPK), generator=gen, dtype=torch.int32)
                    dw = torch.rand(rows, SIM_TOPK, generator=gen)
                    for form in ("put", "serial", "putdoor0", "putdoor1", "grid0", "grid1"):
                        a = ops._PutDoorScratch(x, d, alloc, rows, round_no=3)
                        args = (h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer)
                        if form == "put":
                            lib.formhp_sim_put(a.xep, *args, threads)
                        elif form == "serial":
                            lib.formhp_sim_put_skip(a.xep, *args, tier.data_ptr(), SIM_E, a.seat_ctl.data_ptr(), threads)
                            lib.formhp_sim_door_store_credit(a.dep, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer,
                                                             a.door_ctl.data_ptr(), threads)
                        elif form.startswith("putdoor"):
                            lib.formhp_sim_putdoor_skip(a.xep, a.dep, *args, tier.data_ptr(), SIM_E, a.seat_ctl.data_ptr(), dids.data_ptr(),
                                                        dw.data_ptr(), a.door_ctl.data_ptr(), threads, int(form[-1]))
                        else:
                            gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)
                            lib.formhp_sim_putgrid(a.xep, a.dep, *args, tier.data_ptr(), SIM_E, a.seat_ctl.data_ptr(), dids.data_ptr(),
                                                   dw.data_ptr(), a.door_ctl.data_ptr(), gctl.data_ptr(), 3, 2, 3, threads, int(form[-1]))
                        _no_h_out(a.peer, int(a.xep.peer_req_slot_off) + ops.HEADER_BYTES - a.peer_lo)
                        out[f"put/pb{pb}/t{threads}/r{rows}/l{layer}/{form}"] = dig(a.tensors())
        combos = (("host", 0, (0, 0), False), ("peers", 0, (1, 1), False), ("seat0cpu", 0, (1, 0), True), ("seat1", 1, (0, 1), False),
                  ("peerscpu", 0, (1, 1), True), ("last", last, (0, 0), False))
        for threads in (64, 7):
            for rows in (1, 8, 48):
                for name, layer, want, cpu in combos:
                    p = ops._TailScratch(x, d, "cpu", rows=rows, layer=layer, want=want, cpu=cpu, gen=gen)
                    for form in ("serial", "wait_add", "grid0", "grid1"):
                        if form == "wait_add" and want != (1, 1):
                            continue
                        b = ops._TailScratch(x, d, "cpu", rows=rows, layer=layer, want=want, cpu=cpu, gen=gen, src=p)
                        t = b.t
                        if form == "serial":
                            lib.formhp_sim_wait_add_skip(b.xep, t["total"].data_ptr(), rows, layer, 3, t["seat_ctl"].data_ptr(), threads)
                            lib.formhp_sim_door_wait_add_rows_x(b.dep, layer, rows, t["total"].data_ptr(), t["out"].data_ptr(),
                                                                t["slots"].data_ptr(), SIM_TOPK, rows, 3, t["n_cold"].data_ptr(),
                                                                t["door_ctl"].data_ptr(), threads)
                        elif form == "wait_add":
                            lib.formhp_sim_wait_add(b.xep, t["total"].data_ptr(), rows, layer, 3, threads)
                        else:
                            lib.formhp_sim_tail(b.xep, b.dep, t["total"].data_ptr(), t["out"].data_ptr(), t["slots"].data_ptr(), SIM_TOPK, rows,
                                                layer, 2, t["seat_ctl"].data_ptr(), t["n_cold"].data_ptr(), t["door_ctl"].data_ptr(),
                                                t["grid_ctl"].data_ptr(), 3, threads, int(form[-1]))
                        keys = ("total", "out", "host", "peer0", "peer1", "door", "state", "seat_ctl", "door_ctl")
                        out[f"tail/pb{pb}/t{threads}/r{rows}/{name}/{form}"] = dig([t[k] for k in keys])
    for threads in (256, 96, 1):
        for n_ids in (1, 10, 480):
            ids = torch.randint(-3, SIM_E + 3, (n_ids,), generator=gen, dtype=torch.int32)
            tier = torch.randint(0, 4, (SIM_E,), generator=gen, dtype=torch.uint8)
            o = torch.full((2,), -1, dtype=torch.int32)
            lib.formhp_sim_count_selftest(ids.data_ptr(), n_ids, tier.data_ptr(), SIM_E, o.data_ptr(), threads)
            out[f"count/t{threads}/n{n_ids}"] = o.tolist()
    return out


def order_digests(lib: Any) -> Dict[str, Any]:
    """formhp-v100-1106 follow-up: the two-partner FORMHP-PEER-ORDER kernels over the host simulation (their structs are templated on the
    lane count since; LN = 2 must stay the same bytes): the ABI table, the prep's source / ids / weights / state / counters of a request
    and of a partial for rounds 1..3, the verify's counters on a correct, a corrupted and a header-flagged slot."""
    import ctypes

    from flliper.srt.layers.moe import formhp_peer_order as po

    u32, i32, vp = ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p
    lib.formhp_sim_order_prep.argtypes = [po.OrderTxC, u32, i32]
    lib.formhp_sim_order_verify.argtypes = [po.OrderRxC, u32, i32]
    lib.formhp_order_expect_host.argtypes = [u32] * 9
    lib.formhp_order_expect_host.restype = u32
    lib.formhp_order_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    buf = (ctypes.c_uint64 * 6)()
    out: Dict[str, Any] = {"abi": [int(v) for v in buf[: lib.formhp_order_abi(buf, 6)]]}
    R, Hd, K, E = 4, 64, 4, 256
    for kind, mode in ((po.KIND_REQUEST, 0), (po.KIND_PARTIAL, po.SRC_BF16), (po.KIND_PARTIAL, 0), (po.KIND_PARTIAL, po.WIRE_F32)):
        src = torch.zeros(R * Hd, dtype=torch.int32)
        ids = torch.zeros(R * K, dtype=torch.int32)
        w = torch.zeros(R * K, dtype=torch.int32)
        state = torch.zeros(8, dtype=torch.int64)
        stats = torch.zeros(po.STATS_WORDS, dtype=torch.int64)
        credit = torch.full((1,), 1 << 20, dtype=torch.int32)
        tx = po.OrderTxC()
        tx.src, tx.ids, tx.w = src.data_ptr(), ids.data_ptr(), w.data_ptr()
        tx.credit[0], tx.state, tx.stats, tx.deadline_ns, tx.n_credit = credit.data_ptr(), state.data_ptr(), stats.data_ptr(), 10**9, 1
        tx.kind, tx.mode, tx.salt, tx.rows, tx.hidden, tx.topk, tx.n_experts = kind, mode, po.SALT_UP + 1, R, Hd, K, E
        for r in (1, 2, 3):
            lib.formhp_sim_order_prep(tx, r, 8)
            st = stats.clone()
            st[po.STATS.index("wait_max_ns")] = st[po.STATS.index("wait_sum_ns")] = 0  # measured times
            out[f"prep/k{kind}/m{mode}/r{r}"] = _h(src, ids, w, state, st)
    L, mu, cb = 4, 64, 0x7FFFFFF0
    for case in ("ok", "word", "flagged"):
        n = 16 + 4 * (R * Hd // 2)
        slot = torch.zeros(n + 64, dtype=torch.uint8)
        flag = torch.zeros(1, dtype=torch.int32)
        credit = torch.zeros(1, dtype=torch.int32)
        state = torch.zeros(8, dtype=torch.int64)
        stats = torch.zeros(po.STATS_WORDS, dtype=torch.int64)
        rx = po.OrderRxC()
        rx.slot[0], rx.flag[0], rx.credit[0] = slot.data_ptr(), flag.data_ptr(), credit.data_ptr()
        rx.state, rx.stats, rx.deadline_ns, rx.layers_per_round, rx.max_uses_per_window, rx.counter_base = (
            state.data_ptr(), stats.data_ptr(), 2_000_000, L, mu, cb)
        rx.layer, rx.kind, rx.mode, rx.salt[0], rx.rows, rx.hidden, rx.topk, rx.n_experts, rx.lanes = (
            L - 1, po.KIND_PARTIAL, 0, po.SALT_UP, R, Hd, K, E, 1)
        for r in (1, 2):
            seq = r * L + L - 1
            words = [lib.formhp_order_expect_host(po.KIND_PARTIAL, 0, po.SALT_UP, r, j, R, Hd, K, E) for j in range(R * Hd // 2)]
            hdr1 = 0x80000000 if case == "flagged" else 0
            slot[:16].view(torch.int32).copy_(torch.tensor([seq, hdr1 - (1 << 32) if hdr1 else 0, 1, R], dtype=torch.int64).to(torch.int32))
            slot[16:n].view(torch.int32).copy_(torch.tensor(words, dtype=torch.int64).to(torch.int32))
            if case == "word" and r == 2:
                slot[16 + 40] ^= 1
            use = (cb + seq * mu + 1) & 0xFFFFFFFF
            flag[0] = use - (1 << 32) if use >= (1 << 31) else use
            lib.formhp_sim_order_verify(rx, r, 8)
        stats[int(po.STATS.index("wait_max_ns"))] = 0
        stats[int(po.STATS.index("wait_sum_ns"))] = 0
        out[f"verify/{case}"] = [int(v) for v in stats.tolist()] + [int(credit[0]), int(state[1])]
    return out


def xchg_golden_snapshot(sim_dir: str) -> Dict[str, Any]:
    lib = build_sim(sim_dir)
    return {"backend": backend_ops(), "sim": sim_kernel_digests(lib), "order": order_digests(lib)}

if __name__ == "__main__":
    import json

    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "xchg":
        print(json.dumps(xchg_golden_snapshot(sys.argv[2]), sort_keys=True))
    else:
        print(json.dumps(golden_snapshot(), sort_keys=True))
