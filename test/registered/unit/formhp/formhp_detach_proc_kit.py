"""Process-rank kit of the formhp-t peer-detach tests (not a test module).

Three REAL processes on a CPU gloo world (CUDA_VISIBLE_DEVICES=""), each a
stand-in for one Form B rank: a REAL ``GroupCoordinator`` as the TP group, the
real detach agreement over it (``GroupRendezvous``), the real single-rank twin
(``build_single_rank_twin``, collective), the real in-place collapse on the
host, the real ``DetachedCollectiveGuard``, the real board + heartbeat +
``PeerHealthMonitor`` + ``serve_detached_peer``. Only the peer's flag loop is a
fake (``FakePeerRuntime``: ``serve_forever(should_stop)`` polls like the real
one between rounds). Results go to a per-rank JSON file.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback


class FakePeerRuntime:
    """The idle half of FormhpPeerRuntime.serve_forever: poll ``should_stop`` between rounds."""

    exchange = None

    def __init__(self, die_after_s: float = -1.0):
        self.die_after_s = die_after_s
        self.rounds_served = 0

    def serve_forever(self, should_stop):
        t0 = time.monotonic()
        while not should_stop():
            if 0 <= self.die_after_s <= time.monotonic() - t0:
                raise RuntimeError("fake peer expert pass failed (injected)")
            time.sleep(0.002)
            self.rounds_served += 1
        return self.rounds_served


def _coord(world, rank, name):
    from flliper.srt.distributed.parallel_state import GroupCoordinator

    return GroupCoordinator(group_ranks=[list(range(world))], local_rank=rank, torch_distributed_backend="gloo",
                            use_pynccl=False, use_pymscclpp=False, use_custom_allreduce=False,
                            use_torch_symm_mem_all_reduce=False, use_hpu_communicator=False,
                            use_xpu_communicator=False, use_npu_communicator=False, group_name=name)


def rank_main(rank: int, world: int, port: int, scenario: str, out_dir: str, shm_dir: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["FLLIPER_FORMHP_SHM_DIR"] = shm_dir
    res = {"rank": rank, "scenario": scenario}
    path = os.path.join(out_dir, f"rank{rank}.json")

    def dump():
        with open(path, "w") as fh:
            json.dump(res, fh)

    try:
        import torch
        import torch.distributed as dist

        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
        from flliper.srt import formhp_detach as d
        from flliper.srt.layers.moe.formhp_transport import GroupRendezvous

        world_c = _coord(world, rank, "world")
        tp = _coord(world, rank, "tp")
        rv = GroupRendezvous(tp)
        role = "host" if rank == 0 else f"peer{rank}"
        requested = not (scenario == "mixed" and rank == 2)
        draft = None
        if rank == 0:
            draft = d.DraftHeadStatus(scenario != "sharded", "auto", "test",
                                      () if scenario != "sharded" else ("target.lm_head (tp_size=3, vocab rows [0,5) of 15)",))
        try:
            verdict, board = d.run_detach_agreement(rv, role, requested=requested, draft=draft)
        except d.FormhpDetachRefused as exc:
            res["refused"] = str(exc)
            dist.barrier()  # every rank refused at the same point: the world is still in lockstep
            res["barrier_after_refusal"] = True
            dump()
            return
        res["detach"] = verdict.detach
        twin = d.build_single_rank_twin(world_c)
        hb = d.Heartbeat(board, rank, 0.05).start()
        rv.gather("twin-built")
        if rank == 0:
            old_cpu_pg = tp.cpu_group
            names, old_cpu, old_dev = d.collapse_process_groups({"_TP": tp, "_WORLD": world_c}, twin)
            guard = d.DetachedCollectiveGuard(old_cpu | old_dev).install()
            res["collapsed"] = names
            res["tp_world_after"] = tp.world_size
            res["all_reduce_identity"] = tp.all_reduce(torch.full((3,), 7.0)).tolist()
            res["all_gather_object"] = tp.all_gather_object({"x": 1})
            # the twin's one-rank gloo group still works through torch.distributed
            t = torch.ones(2)
            dist.all_reduce(t, group=tp.cpu_group)
            res["twin_pg_all_reduce"] = t.tolist()
            # formhp-pfsockel-1108: the solo skip on the real one-rank gloo twin -- identity, counted, and its price against gloo
            reps = 200
            c0, s0 = guard.calls, guard.skipped
            t = torch.full((4,), 3.0)
            t0 = time.perf_counter()
            for _ in range(reps):
                dist.all_reduce(t, op=dist.ReduceOp.MIN, group=tp.cpu_group)
                dist.barrier(group=tp.cpu_group)
            us_skip = (time.perf_counter() - t0) * 1e6 / (2 * reps)
            work = dist.all_reduce(t, group=tp.cpu_group, async_op=True)
            work.wait()
            skip_counts = (guard.calls - c0, guard.skipped - s0)
            guard.solo_skip = False
            t0 = time.perf_counter()
            for _ in range(reps):
                dist.all_reduce(t, op=dist.ReduceOp.MIN, group=tp.cpu_group)
                dist.barrier(group=tp.cpu_group)
            us_gloo = (time.perf_counter() - t0) * 1e6 / (2 * reps)
            guard.solo_skip = True
            res["solo_skip"] = {"calls": skip_counts[0], "skipped": skip_counts[1], "values": t.tolist(),
                                "backend": str(dist.get_backend(tp.cpu_group)), "us_skip": us_skip, "us_gloo": us_gloo}
            try:
                dist.all_reduce(torch.ones(1), group=old_cpu_pg)
                res["guard"] = "NOT RAISED"
            except d.FormhpDetachedCollective as exc:
                res["guard"] = str(exc)
            try:
                dist.barrier()
                res["guard_world"] = "NOT RAISED"
            except d.FormhpDetachedCollective as exc:
                res["guard_world"] = str(exc)
            failures = []
            mon = d.PeerHealthMonitor(board, verdict.peers, stale_s=2.0, interval_s=0.05,
                                      on_failure=lambda r, why: failures.append((r, why))).start()
            board.set_state(rank, d.STATE_SERVING, "host")
            if scenario == "shutdown":
                time.sleep(0.5)
                res["peer_states_serving"] = [board.state(p) for p in verdict.peers]
                board.request_shutdown()
                board.set_state(rank, d.STATE_EXITED, "test host exit")
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and any(board.state(p) != d.STATE_EXITED for p in verdict.peers):
                    time.sleep(0.02)
                res["peer_states_final"] = [board.state(p) for p in verdict.peers]
                res["peer_reasons"] = [board.reason(p) for p in verdict.peers]
            elif scenario == "host_dies":
                time.sleep(0.5)
                dump()
                os._exit(0)  # no shutdown record, no state: the peers must see the pid go
            elif scenario in ("peer_killed", "peer_error"):
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and not failures:
                    time.sleep(0.02)
                res["failures"] = failures
                res["check2"] = mon.check(2)
                res["check1"] = mon.check(1)
                board.request_shutdown()
            mon.stop()
            hb.stop()
            guard.uninstall()
        else:
            die = 0.4 if (scenario == "peer_error" and rank == 2) else -1.0
            if scenario == "peer_killed" and rank == 2:
                time.sleep(0.4)
                os.kill(os.getpid(), signal.SIGKILL)
            t0 = time.monotonic()
            try:
                res["stop_reason"] = d.serve_detached_peer(FakePeerRuntime(die), board, rank, verdict.host_rank,
                                                           host_timeout_s=30.0)
            except RuntimeError as exc:
                res["peer_error"] = str(exc)
            res["served_s"] = time.monotonic() - t0
            hb.stop()
        dump()
        # no destroy_process_group: the host's world group is collapsed; exit like the server does
        os._exit(0)
    except BaseException:  # noqa: BLE001
        res["exception"] = traceback.format_exc()
        dump()
        os._exit(3)
