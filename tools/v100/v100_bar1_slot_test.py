#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 S5d: the BAR1 production path of ONE V100 partner, end to end, for a short GPU slot (UNTESTED before the slot).

HOST side (this script, a 595 process on the 5090: the NF container's python / libcuda 595), PEER side (the real V100 peer under nvv):

  1. host:  python tools/v100/v100_bar1_slot_test.py --shm-dir /dev/shm/v100slot --model-dir <NF checkpoint> --v100-bdf 0000:14:00.0
  2. peer:  nvv /opt/flliper/v100/bin/python -I python/flliper/srt/layers/moe/formhp_v100_peer.py \
                --shm-dir /dev/shm/v100slot --rank 1 --bdf 0000:14:00.0
     (the host prints this command at step 3; start it in a second shell. The shm dir must be the SAME host path for both.)

Steps (each prints "STEP n ok" or "ABORT step n: <why>" and exits 1):
  1. CUDA on the 5090 (595), the host window = a shm file (the host-staged inbox shape: the V100 pushes its partials into host RAM),
     < 64 MiB; the board with one external slot
  2. a tiny geometry (host 0, ONE peer = the V100 as rank 1 / seat 0 / tier 1; Qwen3.8-Flash-Next 2560 / top 10, 8 decode rows,
     2 buffers) and a tier map with 2 experts per layer on the V100, the rest CPU (the host computes nothing here)
  3. handshake (formhp_v100_host.build_handshake, peer window kind bar1) -> wait for "pinned"
  4. PeerBar1Mapping.map: the V100's resource1_wc slice, cudaHostRegister(IoMemory) on the 5090, device pointer; probe read back
     THROUGH that mapping (hard abort on a mismatch); layout / tier-map fingerprints
  5. wait for "serving" + the board slot SERVING
  6. one decode window: request (header | h | ids | weights) put from a CUDA tensor on the 5090 over the BAR1 route, flag behind it;
     the V100 pushes its partial into the host window; the host checks header (seq, chunk, rows), finite values, non-zero rows for
     tokens that route to the V100's experts and exactly zero for the token that routes to none
  7. shutdown request on the board, unmap, PASS
5090 memory: the request rows (~40 KiB) + the CUDA context; < 1 GiB.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


def die(step: int, why: str) -> None:
    print(f"ABORT step {step}: {why}", flush=True)
    sys.exit(1)


def ok(step: int, what: str) -> None:
    print(f"STEP {step} ok: {what}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shm-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--v100-bdf", default="0000:14:00.0")
    ap.add_argument("--timeout-s", type=float, default=600.0)
    a = ap.parse_args()
    os.makedirs(a.shm_dir, exist_ok=True)
    os.environ["FLLIPER_FORMHP_SHM_DIR"] = a.shm_dir
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "..", "python"))
    import torch

    from flliper.srt import formhp_detach as fd
    from flliper.srt import formhp_placement as fp
    from flliper.srt.layers.moe import formhp_v100_host as vh
    from flliper.srt.layers.moe.formhp_control import ControlLayout, geometry_with_control
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    # 1 -----------------------------------------------------------------------------------------------------------------------
    if not torch.cuda.is_available():
        die(1, "no CUDA in this process (run it in the NF container / with libcuda 595, the 5090 visible)")
    dev = torch.device("cuda", 0)
    name = torch.cuda.get_device_name(dev)
    if "5090" not in name:
        print(f"WARN step 1: device 0 is {name!r}, not the 5090", flush=True)
    max_cells = vh.boot_max_cells()
    base = dict(host_rank=0, peers=(1,), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8, prefill_sub_chunk_rows=16,
                buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = geometry_with_control(FormhpExchangeGeometry(**base), max_cells)
    if g.window_bytes > 64 << 20:
        die(1, f"window {g.window_bytes} B > 64 MiB")
    host_path = os.path.join(a.shm_dir, "formhp-v100-slot-host.win")

    class _Rv:
        rank, world = 0, 1

        def gather(self, obj):
            return [obj]

    board = fd.open_board(_Rv(), 1, directory=a.shm_dir, external=1)
    board.register(0)
    ok(1, f"{name}, window {g.window_bytes} B, board {board.path} (world {board.world}, external {board.external})")

    # 2 -----------------------------------------------------------------------------------------------------------------------
    tier_of = np.full((48, 512), fp.TIER_CPU, np.uint8)
    slot_of = np.full((48, 512), -1, np.int16)
    cpu_row = np.full((48, 512), -1, np.int32)
    v100_experts = (7, 300)
    for L in range(48):
        tier_of[L, list(v100_experts)] = fp.TIER_PEER1
        slot_of[L, list(v100_experts)] = np.arange(2, dtype=np.int16)
        m = tier_of[L] == fp.TIER_CPU
        cpu_row[L, m] = np.arange(int(m.sum()), dtype=np.int32)
    tm = ExpertTierMap(torch.from_numpy(tier_of), torch.from_numpy(slot_of), torch.from_numpy(cpu_row), device="cpu", n_peers=1)

    class _HostTransport:
        """The host's exchange transport of the slot: own window = the shm file, the V100 route attached in step 4."""

        ordered_puts = True
        window_path = host_path

        def __init__(self):
            self.routes = {}
            self._subs = []
            self._win = None

        def local_window(self, n):
            self._win = vh.ShmWindow.create(host_path, n)
            return torch.frombuffer(self._win.mm, dtype=torch.uint8)

        def stage(self, t):
            for r in self._subs:
                r.stage(t)

        def put(self, dst, ptr, n, offset=0):
            self.routes[dst].put(dst, ptr, n, offset)

        def set_flag(self, dst, offset, value):
            self.routes[dst].set_flag(dst, offset, value)

        def read_flag(self, offset):
            return int(self._t[offset: offset + 4].view(torch.uint32).item())

    tr = _HostTransport()
    ex = FormhpExchangeV2(tr, g, 0, dtype=torch.bfloat16)
    tr._t = ex.window
    ok(2, f"geometry peers {g.peers}, V100 = rank 1 seat 0 tier {fp.TIER_PEER1}, experts {v100_experts} per layer")

    # 3 -----------------------------------------------------------------------------------------------------------------------
    hs = vh.build_handshake(geometry=g, rank=1, boot_id=f"slot-{os.getpid()}", tier_map=tm, prefill=True, max_cells=max_cells,
                            counter_base=0, host_window=vh.host_window_descriptor(ex, a.shm_dir), peer_window={"kind": "bar1"},
                            board_path=board.path, board_world=int(board.world), model_dir=a.model_dir, deadline_s=60.0,
                            host_timeout_s=60.0, decode_buckets=(1, 2, 4, 8))
    vh.write_handshake(a.shm_dir, hs)
    print(f"STEP 3: start the peer now:\n  nvv /opt/flliper/v100/bin/python -I "
          f"{os.path.abspath(os.path.join(here, '..', '..', 'python', 'flliper', 'srt', 'layers', 'moe', 'formhp_v100_peer.py'))} "
          f"--shm-dir {a.shm_dir} --rank 1 --bdf {a.v100_bdf}", flush=True)
    try:
        rep = vh.wait_reply(a.shm_dir, 1, hs["boot_id"], ("pinned",), a.timeout_s)
        vh.check_reply(hs, rep)
    except vh.V100JoinError as exc:
        die(3, str(exc))
    ok(3, f"pinned: {rep.get('peer_window')}")

    # 4 -----------------------------------------------------------------------------------------------------------------------
    try:
        route = vh.PeerBar1Mapping.map(rep["peer_window"])
        vh.check_probe(rep, route.read)
        vh.attach_external_route(tr, 1, route)
    except Exception as exc:  # noqa: BLE001
        die(4, f"{type(exc).__name__}: {exc}")
    ok(4, f"BAR1 mapping of {route.bdf} at {route.bar1_offset:#x} (+{route.size}), dev ptr {route.dev_ptr:#x}, probe read back")

    # 5 -----------------------------------------------------------------------------------------------------------------------
    try:
        vh.wait_reply(a.shm_dir, 1, hs["boot_id"], ("serving",), a.timeout_s)
    except vh.V100JoinError as exc:
        die(5, str(exc))
    missing = fd.wait_external_join(board, [1], 30.0)
    if missing or board.state(1) != fd.STATE_SERVING:
        die(5, f"board slot 1 state {fd.STATE_NAME.get(board.state(1))} (missing {missing})")
    ok(5, "serving, board SERVING")

    # 6 -----------------------------------------------------------------------------------------------------------------------
    T = 3
    gen = torch.Generator().manual_seed(1106)
    h = (torch.randn(T, 2560, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    ids = torch.tensor([[7] + [1] * 9, [300] + [2] * 9, [3] * 10], dtype=torch.int32)  # rows 0 / 1 hit the V100, row 2 none
    for r in range(T):
        ids[r, 1:] = torch.arange(10, 19) + r * 20  # distinct ids, all CPU-tier
    w = torch.full((T, 10), 0.1, dtype=torch.float32)
    t0 = time.monotonic()
    try:
        ex.send_request(h, ids.to(dev), w.to(dev), 0, 0, deadline_s=30.0)
        host_partial = torch.zeros(T, 2560, dtype=torch.float32)
        total = ex.collect_partials(0, 0, host_partial, 1, deadline_s=30.0)
    except Exception as exc:  # noqa: BLE001
        die(6, f"{type(exc).__name__}: {exc}")
    ms = (time.monotonic() - t0) * 1000.0
    if not torch.isfinite(total).all():
        die(6, "non-finite partial")
    n0, n1, n2 = (float(total[r].abs().sum()) for r in range(3))
    if n0 == 0.0 or n1 == 0.0:
        die(6, f"the rows routed to the V100 came back zero ({n0}, {n1})")
    if n2 != 0.0:
        die(6, f"the row routed to no V100 expert came back non-zero ({n2})")
    ok(6, f"decode window round trip {ms:.1f} ms (Python host side), |partial| rows {n0:.3g} / {n1:.3g} / {n2:.3g}")

    # 7 -----------------------------------------------------------------------------------------------------------------------
    board.request_shutdown()
    time.sleep(0.5)
    route.close()
    board.close()
    ok(7, "shutdown requested, BAR1 mapping released")
    print("PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
