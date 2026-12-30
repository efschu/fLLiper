#!/usr/bin/env python3
"""GPU probe for the Form B exchange link (WP11c): validates, on the real cards, the code path the CPU tests cannot.

    python3 scripts/formhp/formhp_transport_probe.py --cards 0,1 [--timeout-s 240] [--iters 200] [--out probe.json]

``--cards`` are NVML indices, first = host (the 5090), the rest = peers (the 3080s); 2 cards = one host + one peer,
3 cards = the real Form B shape. NEEDS A gpuq WINDOW ON THESE CARDS (the probe books nothing); needs
``/dev/dmabuf_holder``, the peer-BAR1 reg key and a writable ``resource1_wc`` of the peer cards (on the host;
a container needs the sysfs files bind-mounted RW and SYS_ADMIN, see the report). PYTHONPATH must contain ``python/``.

What it does (one child process per card, gloo group, all ranks of every stage in lockstep; a hard wall-clock limit:
the parent kills only the children it started after ``--timeout-s``, every child also arms ``signal.alarm``):

  S1 host_staged   ``select_exchange_link(mode="host_staged")``: shared pinned windows, byte check through the real
                   put path (CPU payload and CUDA payload through the async stream), then a ping-pong host <-> peer.
  S2 auto          ``select_exchange_link(mode="auto")``: host -> peer upgraded to the directed BAR1 landing zones when
                   ``open_directed_region`` binds (host -> peer only) and passes its byte check; ping-pong again, with
                   the read-back fence ON and OFF (A/B on the SAME region).

The ping-pong (per size 20 KiB / 1 MiB / 2.64 MiB): the host puts ``[payload @64]`` then flag ``seq`` @0 into the peer's
window, the peer spins on the flag, verifies EVERY payload byte against the sequence pattern (a flag that overtakes its
payload is counted as ``order_violations``, the ordering question of this rig: posted writes are not promised in order),
and answers the same way into the host's window (always host-staged). Reported per size: half-round-trip median / p90 /
max in microseconds, ``order_violations``, ``timeouts``. One ``FORMHPPROBE {json}`` line per rank, then the merged
verdict from the parent; exit 0 only when every stage that ran has zero violations and zero timeouts.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

MARKER = "FORMHPPROBE "
SIZES = (20 * 1024, 1 << 20, 2_768_240)
WINDOW = 4 << 20


# ------------------------------------------------------------------------------------------------ parent
def nvml_uuids(cards):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=30).stdout
    rows = {int(l.split(",")[0]): (l.split(",")[1].strip(), l.split(",")[2].strip()) for l in out.splitlines() if l.strip()}
    missing = [c for c in cards if c not in rows]
    if missing:
        sys.exit(f"NVML index(es) {missing} not found (have {sorted(rows)})")
    return [rows[c][0] for c in cards], [rows[c][1] for c in cards]


def parent(args) -> int:
    import socket

    cards = [int(x) for x in args.cards.split(",")]
    if len(cards) < 2:
        sys.exit("--cards needs at least two NVML indices (host first)")
    uuids, names = nvml_uuids(cards)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID", MASTER_ADDR="127.0.0.1",
               MASTER_PORT=str(port), PYTHONUNBUFFERED="1")
    here = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(here, "..", "..", "python"), env.get("PYTHONPATH", "")])
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--rank", str(r), "--uuids", ",".join(uuids),
                               "--timeout-s", str(int(args.timeout_s * 0.9)), "--iters", str(args.iters)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in range(len(cards))]
    deadline = time.time() + args.timeout_s
    reports, ok = [], True
    for r, p in enumerate(procs):
        try:
            out, err = p.communicate(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()  # our own handle only
            out, err = p.communicate()
            err += f"\nHARD TIMEOUT after {args.timeout_s}s"
        line = [l for l in out.splitlines() if l.startswith(MARKER)]
        rep = json.loads(line[-1][len(MARKER):]) if line else {"rank": r, "failed": {"reason": (err or "no output")[-400:]}}
        reports.append(rep)
        ok &= bool(line) and not rep.get("failed") and p.returncode == 0
    for rep in reports:
        for st, v in (rep.get("stages") or {}).items():
            bad = sum(row.get("order_violations", 0) + row.get("timeouts", 0) for row in v.get("pingpong", []) if isinstance(row, dict))
            ok &= bad == 0
    summary = {"cards": cards, "names": names, "ok": bool(ok), "ranks": reports}
    print(json.dumps(summary, indent=1))
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ child
def sync(torch, dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def pattern(torch, n, seq, dev):
    return ((torch.arange(n, dtype=torch.int64, device=dev) * 31 + seq) % 251).to(torch.uint8)


def pingpong(torch, tr, rank, host, peer, n, iters, dev, win, timeout_s=10.0):
    """Host <-> ``peer`` ping-pong of ``n`` payload bytes; returns this rank's row."""
    lat, viol, tmo = [], 0, 0

    def wait(seq):
        t0 = time.perf_counter()
        while tr.read_flag(0) < seq:
            if time.perf_counter() - t0 > timeout_s:
                return False
        return True

    def check(snap, seq, salt):
        return bool(torch.equal(snap.to("cpu"), pattern(torch, n, seq + salt, "cpu")))

    other = peer if rank == host else host
    for seq in range(1, iters + 1):
        if rank == host:
            pl = pattern(torch, n, seq, dev)
            sync(torch, dev)
            t0 = time.perf_counter()
            tr.stage(pl)
            tr.put(other, pl.data_ptr(), n, 64)
            tr.set_flag(other, 0, seq)
            if not wait(seq):
                tmo += 1
                break
            lat.append((time.perf_counter() - t0) * 1e6 / 2)   # half round trip (includes the peer's snapshot copy)
            if not check(win[64:64 + n], seq, 77):
                viol += 1
        elif rank == peer:
            reply = pattern(torch, n, seq + 77, dev)
            sync(torch, dev)
            if not wait(seq):
                tmo += 1
                break
            snap = win[64:64 + n].clone()                      # device-side / memcpy snapshot, verified AFTER the reply
            tr.stage(reply)
            tr.put(other, reply.data_ptr(), n, 64)
            tr.set_flag(other, 0, seq)
            if not check(snap, seq, 0):
                viol += 1
    lat.sort()
    row = {"bytes": n, "iters": iters, "order_violations": viol, "timeouts": tmo}
    if lat:
        row.update(half_rtt_us_median=round(lat[len(lat) // 2], 1), half_rtt_us_p90=round(lat[int(len(lat) * 0.9)], 1),
                   half_rtt_us_max=round(lat[-1], 1))
    return row


def child(args) -> None:
    signal.signal(signal.SIGALRM, lambda *_: os._exit(3))
    signal.alarm(max(30, args.timeout_s))
    rank, uuids = args.rank, args.uuids.split(",")
    rep = {"rank": rank, "uuid": uuids[rank], "stages": {}}
    try:
        from datetime import timedelta

        import torch
        import torch.distributed as dist

        from flliper.srt.layers.moe import formhp_transport as ft
        from flliper.srt.rigmon.card_probe import _inventory

        mine = [g for g in _inventory()[0] if g["uuid"] == uuids[rank]][0]
        torch.cuda.set_device(int(mine["cuda_index"]))
        dev = torch.device("cuda", int(mine["cuda_index"]))
        to = timedelta(seconds=args.timeout_s)
        dist.init_process_group("gloo", rank=rank, world_size=len(uuids), timeout=to)
        cpu_group = dist.new_group(list(range(len(uuids))), backend="gloo", timeout=to)

        class Rv:
            world = len(uuids)

            def __init__(self):
                self.rank = rank

            def gather(self, obj):
                out = [None] * self.world
                dist.all_gather_object(out, obj, group=cpu_group)
                return out

            def barrier(self):
                dist.barrier(group=cpu_group)

        class GroupShim:  # the two attributes of GroupCoordinator the selection reads
            unique_name = "formhp-probe"

        GroupShim.cpu_group = cpu_group
        rv, peers = Rv(), tuple(range(1, len(uuids)))
        for stage, mode, fences in (("S1_host_staged", "host_staged", (None,)), ("S2_auto", "auto", (True, False))):
            st = rep["stages"][stage] = {"pingpong": []}
            os.environ.pop(ft.ENV_BAR1_FENCE, None)
            link = ft.select_exchange_link(rv, WINDOW, group=GroupShim, device=dev, mode=mode, peers=peers,
                                           log=lambda s, st=st: st.__setitem__("line", s))
            st["chosen"], st["reasons"] = link.name, link.reasons
            for fence in fences:
                if fence is not None:
                    os.environ[ft.ENV_BAR1_FENCE] = "1" if fence else "0"
                tr = link.make(rank)
                win = tr.local_window(WINDOW)
                st.setdefault("routes", {})[f"fence={fence}"] = tr.route_names() if hasattr(tr, "route_names") else {}
                for p in peers:  # one peer at a time; the other ranks wait at the barriers
                    for n in SIZES:
                        rv.barrier()
                        win[:128].zero_()
                        torch.cuda.synchronize(dev)
                        rv.barrier()
                        row = pingpong(torch, tr, rank, 0, p, n, args.iters, dev, win) if rank in (0, p) else {}
                        row.update(peer=p, fence=fence)
                        st["pingpong"].append(row)
            rv.barrier()
            link.close()
    except BaseException as e:  # noqa: BLE001
        rep["failed"] = {"reason": f"{type(e).__name__}: {e}"}
    print(MARKER + json.dumps(rep), flush=True)
    os._exit(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="0,1")
    ap.add_argument("--timeout-s", type=int, default=240)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--uuids", default="")
    args = ap.parse_args()
    if args.rank >= 0:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())
