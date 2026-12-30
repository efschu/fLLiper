# SPDX-License-Identifier: Apache-2.0
"""formhp-drainwait-1108: the device check for the eviction tail -- run it ONCE inside a gpuq window, never while a boot holds
the card (small: ~0.25 GiB VRAM, ~0.25 GiB pinned host):

    CUDA_VISIBLE_DEVICES=<one card> python test/manual/formhp_drainwait_gpu_order.py [--mib 110] [--delay-ms 200]

What it checks on metal with real CUDA events (the CPU tests prove the bookkeeping):
 1. a D2H of a ``--mib`` slot on a side "write" stream, held back by a ``--delay-ms`` spin kernel queued before it (the copy is
    still open when the tail runs -- as in boot f2579097c, where it sat behind the card's work and the expert H2D);
 2. the REAL ``UnifiedRadixCache._evict_tail_pinned`` over a stub tree whose ack queue carries that copy's finish event;
 3. PASS when: the tail returned in << delay (no host wait); the op is left open and pinned (not acked); the CARD is not held
    either (review B2 -- no edge: a marker recorded on the current stream right after the tail completes while the copy is
    still open); the REAL ordinary poll ``writing_check()`` acks it only after the copy landed and releases the pin once; the
    host copy holds the slot's bytes.
 ``--mutant-host-barrier`` sets FLLIPER_FORMHP_DRAIN_GPU_WAIT=0 semantics by calling the old drain instead: check 1 must FAIL.
Exit code non-zero on any FAIL. Nothing here changes a setting."""
from __future__ import annotations

import argparse
import sys
import time
import types

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=110)
    ap.add_argument("--delay-ms", type=float, default=200.0)
    ap.add_argument("--mutant-host-barrier", action="store_true")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "needs the GPU window"
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC, _OngoingWriteThrough

    fails = []

    def check(name, ok, extra=""):
        print(("PASS " if ok else "FAIL ") + name + (" " + extra if extra else ""), flush=True)
        if not ok:
            fails.append(name)

    n = a.mib * 1024 * 1024 // 2
    slot = torch.full((n,), 1.0, dtype=torch.bfloat16, device="cuda")
    host = torch.zeros((n,), dtype=torch.bfloat16, pin_memory=True)
    cur = torch.cuda.current_stream()
    ws = torch.cuda.Stream()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda._sleep(10_000_000)
    torch.cuda.synchronize()
    cyc_per_ms = 10_000_000 / max(1e-6, (time.perf_counter() - t0) * 1e3)

    start_ev, fin_ev = torch.cuda.Event(), torch.cuda.Event()
    start_ev.record(cur)
    with torch.cuda.stream(ws):
        ws.wait_event(start_ev)
        torch.cuda._sleep(int(cyc_per_ms * a.delay_ms))                      # the copy is held back
        host.copy_(slot, non_blocking=True)                                  # the D2H reading the slot
        fin_ev.record(ws)

    node = types.SimpleNamespace(id=7)
    t = types.SimpleNamespace()
    t.cache_controller = types.SimpleNamespace(ack_write_queue=[(start_ev, fin_ev, [7])], write_policy="write_back")
    t.ongoing_write_through = {7: _OngoingWriteThrough(node, None, [node])}
    t._drain_depth_every = 0
    locks = {"n": 0}
    acked = []

    def _inc(nd):
        locks["n"] += 1
        return types.SimpleNamespace(to_dec_params=lambda: ("pin", nd.id))

    def _fin(ack_id):
        e = t.ongoing_write_through.pop(ack_id)
        acked.append(ack_id)
        if e.lock_params is not None:
            locks["n"] -= 1

    t.inc_lock_ref = _inc
    t._finish_write_through_ack = _fin
    t.writing_check = types.MethodType(URC.writing_check, t)
    t._count_ready_acks = types.MethodType(URC._count_ready_acks, t)

    th = time.perf_counter()
    if a.mutant_host_barrier:
        t.writing_check(write_back=True)
    else:
        URC._evict_tail_pinned(t)
    host_ms = (time.perf_counter() - th) * 1e3
    marker = torch.cuda.Event()
    marker.record(cur)                                                       # the next work on the current stream
    t_m = time.perf_counter()
    while not marker.query() and time.perf_counter() - t_m < 5.0:
        time.sleep(0.0005)
    card_free = marker.query() and not fin_ev.query()
    open_after = not fin_ev.query()
    pinned_open = acked == [] and locks["n"] == 1
    t.writing_check()                                                        # ordinary poll while open: nothing
    acked_early = list(acked)
    torch.cuda.synchronize()
    t.writing_check()                                                        # landed: acked, pin released once

    check("tail_host_ms_small", host_ms < 0.25 * a.delay_ms, f"host_ms={host_ms:.2f} delay_ms={a.delay_ms:.0f}")
    check("op_left_open_and_pinned", open_after and pinned_open, f"open_after={open_after} locks={locks['n']}")
    check("card_not_held_by_the_tail", card_free, "(marker after the tail completed while the copy was open)")
    check("poll_acks_only_after_landing_and_releases_once", acked_early == [] and acked == [7] and locks["n"] == 0,
          f"early={acked_early} acked={acked} locks={locks['n']}")
    check("host_copy_has_the_slot_bytes", bool((host == 1.0).all().item()))
    print(f"numbers: mib={a.mib} delay_ms={a.delay_ms:.0f} tail_host_ms={host_ms:.3f} mutant={int(a.mutant_host_barrier)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
