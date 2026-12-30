#!/usr/bin/env python3
"""GPU smoke of the captured Form B host window (formhp-v-1025, WP15): capture + replay N rounds on the host card against a FAKE peer pair
and a FAKE mapped door, compare with the eager runtime, print ms/window.

    # on the host / in the dev container, ONE card (the 5090 is the host card), inside a gpuq window on that card:
    PYTHONPATH=python python3 scripts/formhp/formhp_graph_smoke.py --rounds 200 --layers 48 --rows 4 --out smoke.json
    # the same script on CPU (no GPU, no kernels: ReferenceGraphBackend, eager graph-window path): the CPU test uses it
    PYTHONPATH=python CUDA_VISIBLE_DEVICES= python3 scripts/formhp/formhp_graph_smoke.py --cpu-dry --layers 4 --rounds 3 --rows 3

NEEDS A gpuq WINDOW on the host card (it books nothing; ~100 MiB of VRAM + the graph pool). Touches no container, no port. It does NOT
need the 3080s: the two peers are THREADS of this process serving a cheap exact "diagonal expert" (``y = sum_j w_j * s[e_j] * x`` with small
integer / dyadic values, so every summation order is exact and the dense reference is bit-exact), through the real host-staged shared
pinned window the host kernels write / read directly (the real exchange wire format, ``FormhpExchangeV2``). The CPU door is a Python
poller thread over a real ``cudaHostAlloc(Mapped)`` mailbox (``formhp_door_runtime.DoorBlock``), dense like the C++ one (serves seq =
last + 1, aborts a gap). The GPU kernels under test are the real ones: ``formhp_xchg_put`` / ``formhp_xchg_wait_add`` and the door store /
wait+copy kernels, launched on the capture stream.

Phases (each on a FRESH world: the door is dense, rounds start at 0):
  1. eager: ``FormhpHostRuntime._window`` (the Python flag/door loop, CUDA tensors), N rounds -> outputs, ms/window.
  2. graph: DRY warm-up forwards (sentinel abort word: nothing is communicated), ``torch.cuda.CUDAGraph`` capture of the L-layer program under a
     HostSyncGuard (any host read in the captured region is reported), N replays (each: fill static inputs, before_replay, replay,
     after_replay) -> outputs, ms/window synced per round and pipelined (N replays back to back, one sync).
  3. compare: graph == eager bit for bit on the same inputs; both == the dense reference; abort word == 0; stats read after the run.

Output: one ``FORMHP-GRAPH-SMOKE {json}`` line (also written to ``--out``). Exit 0 iff match_eager and match_dense and no abort and no guard
violation. A capture failure prints the NAMED refusal (failing op, layer, cause) and exits 2. What a failure means is in the report
(formhp-v-1025.md, "GPU smoke").
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.moe.formhp_transport import HostStagedExchangeTransport, SharedWindows, register_host_range, window_layout

MARKER = "FORMHP-GRAPH-SMOKE "
HOST, P1, P2 = 0, 1, 2


# --------------------------------------------------------------------------------------------------------------------------
# the fake model: a diagonal expert (exact arithmetic)
# --------------------------------------------------------------------------------------------------------------------------
@dataclass
class Model:
    layers: int
    experts: int
    hidden: int
    topk: int
    tmap: ExpertTierMap
    scale: torch.Tensor  # [L, E] int-valued fp32, the expert's diagonal
    arena: Dict[int, torch.Tensor] = field(default_factory=dict)  # tier -> [L, slots] scales by arena row / cpu row

    @staticmethod
    def build(layers: int, experts: int, hidden: int, topk: int, seed: int = 7) -> "Model":
        rng = np.random.default_rng(seed)
        heat = rng.integers(0, 1000, (layers, experts))
        caps = {TIER_HOST: int(experts * 0.4), TIER_PEER1: int(experts * 0.2), TIER_PEER2: int(experts * 0.2)}
        caps[TIER_CPU] = experts - sum(caps.values())
        tables = deal_placement(heat, caps, num_experts=experts, num_layers=layers, heat_source="smoke")
        tmap = ExpertTierMap.from_placement(tables, device="cpu")
        scale = torch.from_numpy(rng.integers(-2, 3, (layers, experts)).astype(np.float32))
        m = Model(layers, experts, hidden, topk, tmap, scale)
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
            n = caps[tier]
            a = torch.zeros(layers, max(n, 1))
            for layer in range(layers):
                tier_row = tmap.tier_of[layer]
                for e in torch.nonzero(tier_row == tier).reshape(-1).tolist():
                    key = int(tmap.cpu_row[layer, e]) if tier == TIER_CPU else int(tmap.slot_of[layer, e])
                    a[layer, key] = scale[layer, e]
            m.arena[tier] = a
        return m

    def tier_fn(self, tier: int, device: str = "cpu"):
        arena = self.arena[tier].to(device)

        def fn(layer, h, slots, weights):
            sc = arena[layer][slots.long().clamp(min=0)]
            coef = (weights.to(torch.float32) * sc * (slots >= 0)).sum(dim=1, keepdim=True)
            return coef * h.to(torch.float32)

        return fn

    def dense(self, layer: int, h, ids, w, shared=None):
        s = self.scale[layer].to(h.device)[ids.long()]  # [T, k]
        out = (w.to(torch.float32) * s).sum(dim=1, keepdim=True) * h.to(torch.float32)
        return out if shared is None else out + shared


def make_inputs(model: Model, rows: int, seed: int, device: str):
    g = torch.Generator().manual_seed(seed)
    L, E, K, H = model.layers, model.experts, model.topk, model.hidden
    h = torch.randint(-3, 4, (L, rows, H), generator=g).float().to(torch.bfloat16)
    ids = torch.stack([torch.rand(rows, E, generator=g).topk(K).indices for _ in range(L)])
    w = torch.randint(1, 9, (L, rows, K), generator=g).float() / 8.0
    sh = torch.randint(-1, 2, (L, rows, H), generator=g).float()
    return tuple(t.to(device) for t in (h, ids, w, sh))


# --------------------------------------------------------------------------------------------------------------------------
# the fake mapped door: a dense Python poller over a real (pinned, mapped) mailbox + the door as the Reference backend sees it
# --------------------------------------------------------------------------------------------------------------------------
class MappedPoller(threading.Thread):
    """Serves door requests exactly like the C++ poller's protocol (dense: seq = last + 1; stamp check; response trailer; DONE)."""

    def __init__(self, door: R.Door, engine, deadline_s: float = 30.0):
        super().__init__(name="formhp-smoke-door-poller", daemon=True)
        self.door, self.engine, self.deadline_s = door, engine, deadline_s
        self.stop_flag = threading.Event()
        self.served = 0
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        d, lay = self.door, self.door.layout
        lpr, k, H = d.layers_per_round, lay.topk, lay.hidden
        nxt = 1
        try:
            while not self.stop_flag.is_set():
                v = R.load_u64(d.base + D.OFF_REQ)
                if v < nxt or v == D.RELEASE_WORD:
                    time.sleep(0)
                    continue
                if v != nxt:
                    raise RuntimeError(f"dense door: request {v}, expected {nxt} (lost request)")
                base = d.base + lay.req_slot_off(nxt)
                n = R.load_u64(base + lay.req_trailer_off)
                stamp = R.load_u64(base + lay.req_trailer_off + D.WORD_BYTES)
                if stamp != nxt:
                    raise RuntimeError(f"door stamp {stamp} != seq {nxt}")
                resp = d.base + lay.resp_slot_off(nxt)
                if n:
                    x = torch.frombuffer(bytearray((ctypes.c_char * (n * H * 2)).from_address(base)), dtype=torch.bfloat16).view(n, H)
                    ids = torch.frombuffer(bytearray((ctypes.c_char * (n * k * 4)).from_address(base + lay.req_ids_off)), dtype=torch.int32).view(n, k)
                    w = torch.frombuffer(bytearray((ctypes.c_char * (n * k * 4)).from_address(base + lay.req_w_off)), dtype=torch.float32).view(n, k)
                    layer = (nxt - 1) % lpr
                    out = self.engine(layer, x, ids, w).to(torch.float32).contiguous()
                    ctypes.memmove(resp, out.numpy().ctypes.data, n * H * 4)
                R.store_u64(resp + lay.resp_trailer_off, n)
                R.store_u64(resp + lay.resp_trailer_off + D.WORD_BYTES, nxt)
                R.store_u64(d.base + D.OFF_DONE, nxt)
                self.served += 1
                nxt += 1
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
            R.store_u64(d.base + D.OFF_DONE, D.RELEASE_WORD)


class MappedDoorTier(fw.CpuTier):
    """The Python emulation of the door kernels over the mapped mailbox (the CPU dry run's door; the GPU run uses the real kernels on it)."""

    dense = True

    def __init__(self, door: R.Door, max_rows: int, deadline_ns: int = 30_000_000_000):
        self.door, self.max_rows, self.deadline_ns = door, max_rows, deadline_ns

    def submit(self, round_no, layer, h, slots, weights):
        d, lay = self.door, self.door.layout
        n = int(h.shape[0])
        seq = D.door_seq(round_no, layer, d.layers_per_round)
        base = d.base + lay.req_slot_off(seq)
        hb = h.contiguous().view(torch.uint8).reshape(-1).cpu().numpy()
        ctypes.memmove(base, hb.ctypes.data, hb.nbytes)
        sb = slots.to(torch.int32).contiguous().cpu().numpy()
        ctypes.memmove(base + lay.req_ids_off, sb.ctypes.data, sb.nbytes)
        wb = weights.to(torch.float32).contiguous().cpu().numpy()
        ctypes.memmove(base + lay.req_w_off, wb.ctypes.data, wb.nbytes)
        R.store_u64(base + lay.req_trailer_off, n)
        R.store_u64(base + lay.req_trailer_off + D.WORD_BYTES, seq)
        R.store_u64(d.base + D.OFF_REQ, seq)
        return fw._DoorTicket(seq=seq, rows=n, layer=layer)

    def submit_empty(self, round_no, layer):
        return self.submit(round_no, layer, torch.zeros(0, self.door.layout.hidden, dtype=torch.bfloat16),
                           torch.zeros(0, self.door.layout.topk, dtype=torch.int32), torch.zeros(0, self.door.layout.topk))

    def collect(self, ticket):
        if ticket is None:
            return None
        d, lay = self.door, self.door.layout
        code, _v = D.spin_wait(lambda: R.load_u64(d.base + D.OFF_DONE), ticket.seq, lambda: 0, self.deadline_ns)
        if code != D.WAIT_OK:
            raise fw.FormhpCpuTierDeadline(f"fake door did not answer seq {ticket.seq}")
        if ticket.rows == 0:
            return None
        base = d.base + lay.resp_slot_off(ticket.seq)
        raw = bytes((ctypes.c_char * (ticket.rows * lay.hidden * 4)).from_address(base))
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(ticket.rows, lay.hidden).clone()


# --------------------------------------------------------------------------------------------------------------------------
# the world: host runtime + two peer threads + door
# --------------------------------------------------------------------------------------------------------------------------
def make_windows(window_bytes: int, world: int, pin: bool) -> SharedWindows:
    lay = window_layout(window_bytes, world)
    fd, path = tempfile.mkstemp(prefix="formhp-smoke-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    os.close(fd)
    with open(path, "wb") as f:
        f.truncate(lay.total)
    tensor = torch.from_file(path, shared=True, size=lay.total, dtype=torch.uint8)
    pinned = False
    if pin and torch.cuda.is_available():
        # idempotent + error-clean (GPU smoke 26.10.: the eager world's window was never unregistered, the graph world's mmap got the same
        # address back, the failed register left cudaErrorHostMemoryAlreadyRegistered as the last error and torch.zeros died on it)
        pinned = register_host_range(tensor.data_ptr(), lay.total)
    os.unlink(path)
    return SharedWindows(lay, tensor, pinned, path)


@dataclass
class World:
    model: Model
    host: fw.FormhpHostRuntime
    exchanges: Dict[int, FormhpExchangeV2]
    peers: Dict[int, fw.FormhpPeerRuntime]
    threads: List[threading.Thread]
    stop: threading.Event
    block: R.DoorBlock
    poller: MappedPoller
    windows: SharedWindows
    errors: List[BaseException] = field(default_factory=list)

    def close(self) -> None:
        self.stop.set()
        self.poller.stop_flag.set()
        for t in self.threads + [self.poller]:
            t.join(10.0)
        self.block.close()
        self.windows.close()  # cudaHostUnregister: the next world of this process may be handed the same virtual address


def build_world(model: Model, rows: int, device: str, *, graph_door: bool, deadline_s: float = 30.0) -> World:
    L, K, H = model.layers, model.topk, model.hidden
    cuda = device.startswith("cuda")
    base = dict(host_rank=HOST, peers=(P1, P2), hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=max(rows, 8),
                prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=L, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = FormhpExchangeGeometry(**base)
    sw = make_windows(max(geo.window_bytes, 3 * 65536), 3, pin=cuda)
    ex = {r: FormhpExchangeV2(HostStagedExchangeTransport(sw, r, device=torch.device(device) if (cuda and r == HOST) else None), geo, r,
                              dtype=torch.bfloat16) for r in (HOST, P1, P2)}
    block = R.DoorBlock(D.MailboxLayout(max_rows=max(rows, 8), hidden=H, topk=K), 1, L, backend="cuda" if cuda else "mmap")
    door = block.doors[0]
    cpu_engine = model.tier_fn(TIER_CPU, "cpu")
    poller = MappedPoller(door, cpu_engine)
    poller.start()
    host_map = ExpertTierMap(model.tmap.tier_of.clone(), model.tmap.slot_of.clone(), model.tmap.cpu_row.clone(), device=device)
    door_tier = MappedDoorTier(door, max_rows=max(rows, 8))
    host = fw.FormhpHostRuntime(ex[HOST], host_map, model.tier_fn(TIER_HOST, device), cpu_tier=door_tier, deadline_s=deadline_s,
                                instruments=False)
    stop = threading.Event()
    peers, threads, errors = {}, [], []
    for r, tier in ((P1, TIER_PEER1), (P2, TIER_PEER2)):
        pm = ExpertTierMap(model.tmap.tier_of.clone(), model.tmap.slot_of.clone(), model.tmap.cpu_row.clone(), device="cpu")
        peers[r] = fw.FormhpPeerRuntime(ex[r], pm, tier, model.tier_fn(tier, "cpu"), deadline_s=deadline_s)

        def loop(p=peers[r]):
            try:
                p.serve_forever(stop.is_set)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=loop, name=f"formhp-smoke-peer{r}", daemon=True)
        t.start()
        threads.append(t)
    return World(model, host, ex, peers, threads, stop, block, poller, sw, errors)


# --------------------------------------------------------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------------------------------------------------------
def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run_eager(model: Model, inputs, rounds: int, device: str) -> Tuple[List[List[torch.Tensor]], float, str]:
    h, ids, w, sh = inputs
    rows = int(h.shape[1])
    wld = build_world(model, rows, device, graph_door=False)
    try:
        wld.host.cpu_tier = MappedDoorTier(wld.block.doors[0], max_rows=max(rows, 8))
        outs, t_total = [], 0.0
        for r in range(rounds):
            _sync(device)
            t0 = time.perf_counter()
            cur = []
            for layer in range(model.layers):
                cur.append(wld.host.moe_forward(layer, h[layer], ids[layer], w[layer], shared_out=sh[layer]))
            _sync(device)
            t_total += time.perf_counter() - t0
            outs.append([o.clone() for o in cur])
        if wld.errors or wld.poller.error:
            raise RuntimeError(f"eager world failed: {wld.errors or wld.poller.error}")
        return outs, t_total * 1000.0 / (rounds * model.layers), ""
    finally:
        wld.close()


def run_graph(model: Model, inputs, rounds: int, device: str, cpu_dry: bool, guard_capture: bool, compact_align: bool = False):
    h, ids, w, sh = inputs
    rows, L = int(h.shape[1]), model.layers
    cuda = device.startswith("cuda") and not cpu_dry
    wld = build_world(model, rows, device, graph_door=True)
    summary: Dict[str, Any] = {}
    try:
        rt = wld.host
        state = gw.GraphState(device)
        door = wld.block.doors[0]
        if cuda:
            from flliper.srt.layers.moe import formhp_graph_ops as ops

            spec = door.layer(0).endpoint_spec(deadline_ns=2_000_000_000)
            backend = ops.CudaGraphBackend(rt.exchange, spec, state.ptr, deadline_ns=2_000_000_000)
        else:
            rt.host_experts = as_device_kernel(rt.host_experts)
            backend = gw.ReferenceGraphBackend(rt.exchange, MappedDoorTier(door, max_rows=max(rows, 8)), state, deadline_s=30.0)
        if cuda and compact_align:
            # formhp-v2-1026: the host tier of the real boot builds its Marlin align with the one-program Triton kernel of formhp-s
            # (compact_align): it must be COMPILED in a DRY warm-up (a first compile inside a capture fails) and CAPTURE like any other
            # kernel. The smoke's fake tier cannot run Marlin, so it runs the same align on its own slots, result unused, as an extra op.
            from flliper.srt.layers.moe import formhp_compact_align as CA

            inner, n_slots = rt.host_experts, int(model.experts)

            def with_align(layer, h, slots, weights):
                CA.compact_align(slots, 16, n_slots)
                return inner(layer, h, slots, weights)

            rt.host_experts = with_align
            summary["compact_align"] = "triton" if CA.triton_supported(n_slots) else "torch"
        mode = {"capture": False}
        graph = gw.FormhpGraphRuntime(rt, backend, state=state, heat=False, capture_mode=lambda: mode["capture"],
                                      **({} if cuda else {"capturing": lambda: False}))
        rt.cpu_tier = MappedDoorTier(door, max_rows=max(rows, 8))
        s_h, s_ids, s_w, s_sh = (t.clone() for t in inputs)  # static input buffers (the graph reads these addresses)
        s_out: List[Optional[torch.Tensor]] = [None] * L

        def program():
            for layer in range(L):
                s_out[layer] = graph.moe_forward(layer, s_h[layer], s_ids[layer], s_w[layer], shared_out=s_sh[layer])

        g = torch.cuda.CUDAGraph() if cuda else None
        viol: Dict[str, int] = {}
        t_cap = time.perf_counter()
        try:
            if cuda:
                mode["capture"] = True
                with graph.capture_prep():
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(2):  # DRY warm-ups (sentinel armed by the first window)
                            program()
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    with torch.cuda.graph(g):
                        # the guard is entered INSIDE the capture context (torch.cuda.graph itself synchronizes on enter)
                        gd = HostSyncGuard()
                        if guard_capture:
                            gd.__enter__()
                        try:
                            program()
                        finally:
                            if guard_capture:
                                gd.__exit__(None, None, None)
                                viol = gd.summary()
                mode["capture"] = False
        except gw.FormhpGraphCaptureRefused as exc:
            return None, None, {"capture_refused": {"op": exc.op, "layer": exc.layer, "cause": exc.cause}}
        summary["capture_s"] = round(time.perf_counter() - t_cap, 3)
        summary["guard_violations"] = viol
        outs, t_sync = [], 0.0
        for r in range(rounds):
            for dst, src in zip((s_h, s_ids, s_w, s_sh), inputs):
                dst.copy_(src)
            _sync(device)
            t0 = time.perf_counter()
            if cuda:
                graph.before_replay()
                g.replay()
                graph.after_replay()
            else:
                program()  # the eager window path of the same program advances the cursor and the device round itself
            _sync(device)
            t_sync += time.perf_counter() - t0
            outs.append([o.clone() for o in s_out])
            graph.drain(force=True)
        summary["ms_per_window_synced"] = round(t_sync * 1000.0 / (rounds * L), 4)
        if cuda:  # pipelined: N replays back to back, one sync
            t0 = time.perf_counter()
            n_pipe = max(1, min(rounds, 50))
            for _ in range(n_pipe):
                graph.before_replay()
                g.replay()
                graph.after_replay()
            torch.cuda.synchronize()
            summary["ms_per_window_pipelined"] = round((time.perf_counter() - t0) * 1000.0 / (n_pipe * L), 4)
            graph.drain(force=True)
        summary["abort_word"] = state.abort_word()
        summary["cursor_round"] = rt._cursor.round
        summary["door_served"] = wld.poller.served
        summary["errors"] = [repr(e) for e in (wld.errors + ([wld.poller.error] if wld.poller.error else []))]
        return outs, summary["ms_per_window_synced"], summary
    finally:
        wld.close()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=2560)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--rows", type=int, default=4, help="T of the captured bucket (<= 8)")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--cpu-dry", action="store_true", help="no GPU: ReferenceGraphBackend, no capture (the CPU test runs this)")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--no-compact-align", action="store_true", help="skip the formhp-s Triton align op inside the captured tier call (CUDA only)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    cuda = torch.cuda.is_available() and not a.cpu_dry
    device = "cuda:0" if cuda else "cpu"
    if a.rows > 8:
        sys.exit("--rows must be <= 8 (the door slot)")
    model = Model.build(a.layers, a.experts, a.hidden, a.topk)
    inputs = make_inputs(model, a.rows, seed=11, device=device)
    e_outs, e_ms, _ = run_eager(model, inputs, max(2, min(a.rounds, 5)), device)
    g_outs, _g_ms, g_sum = run_graph(model, inputs, a.rounds, device, cpu_dry=not cuda, guard_capture=not a.no_guard,
                                        compact_align=not a.no_compact_align)
    result: Dict[str, Any] = {"device": device, "layers": a.layers, "rows": a.rows, "rounds": a.rounds, "eager_ms_per_window": round(e_ms, 4)}
    if g_outs is None:
        result.update(g_sum)
        result["ok"] = False
        print(MARKER + json.dumps(result), flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(result, f)
        return 2
    h, ids, w, sh = inputs
    dense = [model.dense(l, h[l], ids[l], w[l], sh[l]).to(torch.bfloat16) for l in range(a.layers)]
    match_eager = all(torch.equal(g, e) for go in g_outs for g, e in zip(go, e_outs[0]))  # same inputs every round
    match_dense = all(torch.equal(o[l].float(), dense[l].float()) for o in g_outs for l in range(a.layers))
    eager_dense = all(torch.equal(e[l].float(), dense[l].float()) for e in e_outs for l in range(a.layers))
    result.update(g_sum)
    result.update(match_eager=bool(match_eager), match_dense=bool(match_dense), eager_matches_dense=bool(eager_dense))
    result["speedup_vs_eager_synced"] = round(e_ms / result["ms_per_window_synced"], 2) if result.get("ms_per_window_synced") else None
    result["ok"] = bool(match_eager and match_dense and eager_dense and result["abort_word"] == 0 and not result["guard_violations"]
                        and not result["errors"])
    print(MARKER + json.dumps(result), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
