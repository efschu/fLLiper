# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode world membership (13.11.2026): the REAL scheduler rank in a foreign interpreter.

The V100 ranks become members of the Form B rank world like the 3080 (rank_role host,worker,worker,worker,worker, rank-tp-ratio 1,0,0,0,0; "TP" is only the code name
of the rank world): they run ``init_distributed_environment`` and the detach agreement of the real scheduler, not the lean peer entry and not ExternalJoin. What stopped that was the import of
``managers/scheduler`` under torch 2.10 / sm70; measured 13.11. in the clone venv /opt/flliper/v100 (the server image's pure packages + torchvision 0.25.0, sgl_kernel absent):
``import flliper.srt.managers.scheduler`` works. So a rank-world member that sits behind the second driver is started exactly like the server starts every rank -- the arguments of
``run_scheduler_process`` -- only by ``subprocess.Popen`` in the card's interpreter (``foreign_rank.launch_scheduler_rank``), not by ``mp.Process``:

  python -I foreign_scheduler_main.py --ready-fd N --payload FILE --tp-rank R [--gpu-id G --bdf B]

``--payload`` is the by-reference pickle ``(server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank, dp_rank)`` of ``Engine._launch_scheduler_processes``
(readable here: the clone venv imports the whole flliper tree); the ready pipe is the write end of the pipe every rank gets, ``pipe_writer.send({"status": "ready", ...})`` is the scheduler's
own. The process name (setproctitle is in the clone venv) is ``flliper::scheduler_TP<n>`` as the scheduler itself sets it. CUDA_VISIBLE_DEVICES is the UUID of the rank's card
(``foreign_rank_cards.bind``): ``cuda:0`` inside the process, one card per process.

Where this breaks on sm70 (the model runner, the layers, graph capture) the boot names it; the rank dies, the engine's readiness wait names the rank, and the container falls back.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import Any, Callable, List, Optional, Sequence

EXIT_STATIC = 78
FAULT_DIR = "/tmp"   # fixed (the rank's env is built from nothing: no TMPDIR): the host's death note reads <FAULT_DIR>/foreign-rank-fault-r<rank>.txt


def fault_note_path(tp_rank: int) -> str:
    return os.path.join(FAULT_DIR, f"foreign-rank-fault-r{int(tp_rank)}.txt")


def _note_fault(tp_rank: Optional[int], reason: str) -> None:
    """The one-line reason of a static fault for the HOST (review-style visibility, boot LA3 13.11.: the reason stood only on this process's stderr, the death line said 'rc 78' alone). Best effort."""
    if tp_rank is None:
        return
    try:
        with open(fault_note_path(tp_rank), "w") as fh:
            fh.write(" ".join(str(reason).split())[:300] + "\n")
    except OSError:
        pass


def parse(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="foreign_scheduler_main", add_help=False)
    ap.add_argument("--ready-fd", type=int, required=True)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--tp-rank", type=int, required=True)
    ap.add_argument("--gpu-id", type=int, default=None)
    ap.add_argument("--bdf", default="")
    # the words every foreign rank's command line carries (foreign_rank.child_argv + the gate's ensure_shm_dir: ``--shm-dir D``): the peer entry needs them, a rank-world member gets its board directory
    # from FLLIPER_FORMHP_SHM_DIR like every scheduler (the flag only fills that variable when the server's environment lacks it). Boot LA3 13.11.: "unknown argument(s) ['--shm-dir', ...]" rc 78.
    ap.add_argument("--shm-dir", default=None)
    ns, extra = ap.parse_known_args(list(argv))
    if extra:
        raise ValueError(f"unknown argument(s) {extra}")
    return ns


def load_payload(path: str) -> tuple:
    """The by-reference pickle of ``spawn_payload.by_reference`` (the file holds ``pickle.dumps(obj)``); removed after the read like the child of a spawn does."""
    with open(path, "rb") as f:
        obj = pickle.loads(f.read())
    try:
        os.unlink(path)
    except OSError:
        pass
    if not isinstance(obj, tuple) or len(obj) != 9:
        raise ValueError(f"payload {path!r} is not the 9-tuple of run_scheduler_process (got {type(obj).__name__} of {len(obj) if hasattr(obj, '__len__') else '?'})")
    return obj


def _rank_in(argv: Sequence[str]) -> Optional[int]:
    """``--tp-rank N`` of a command line that failed to parse otherwise."""
    a = list(argv)
    try:
        return int(a[a.index("--tp-rank") + 1])
    except (ValueError, IndexError):
        return None


def partner_without_tokenizer(server_args: Any, tp_rank: Any, env: Optional[dict] = None) -> bool:
    """nemochonk-1220 (v100): a world member is a Form B PARTNER -- it detaches after the construction and never handles a request, so it needs no tokenizer and no
    processor (``skip_tokenizer_init`` for THIS rank only; the host keeps its own). Boot 20.12.2026 (Mistral Large 5 on the V100 members): the member's
    venv (mistral_common 1.11.5) refused the checkpoint's tekken.json in ``Scheduler.init_tokenizer`` (``reasoning_effort ... Input should be 'none' or 'high'``)
    and both V100 ranks died before the model was built. Only under Form B (``FLLIPER_FORMHP``) and only on server args that carry the field; returns whether it
    was set."""
    e = os.environ if env is None else env
    if str(e.get("FLLIPER_FORMHP", "") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if not hasattr(server_args, "skip_tokenizer_init") or bool(getattr(server_args, "skip_tokenizer_init")):
        return False
    server_args.override("foreign_scheduler.partner_without_tokenizer", skip_tokenizer_init=True)
    print(f"[foreign-scheduler] rank {tp_rank}: no tokenizer / processor (a Form B partner never tokenizes: skip_tokenizer_init=True for this rank; the host keeps its own)",
          file=sys.stderr, flush=True)
    return True


def run(argv: Sequence[str], runner: Optional[Callable[..., Any]] = None) -> int:
    """Parse, load the arguments, call ``run_scheduler_process`` (``runner`` is injectable for tests). Returns the exit code: a static fault is 78 after a ``failed`` message on the pipe."""
    from multiprocessing.connection import Connection

    try:
        ns = parse(argv)
        os.fstat(ns.ready_fd)
    except (ValueError, OSError, SystemExit) as exc:
        print(f"[foreign-scheduler] FEHLER (static): {exc}", file=sys.stderr, flush=True)
        _note_fault(_rank_in(argv), f"foreign scheduler entry: {exc}")
        return EXIT_STATIC
    if ns.shm_dir and not os.environ.get("FLLIPER_FORMHP_SHM_DIR"):
        os.environ["FLLIPER_FORMHP_SHM_DIR"] = ns.shm_dir
    pipe = Connection(ns.ready_fd, readable=False)
    try:
        args = load_payload(ns.payload)
        server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank, dp_rank = args
        if int(tp_rank) != ns.tp_rank:
            raise ValueError(f"--tp-rank {ns.tp_rank} disagrees with the payload ({tp_rank})")
        if ns.gpu_id is not None and int(ns.gpu_id) != int(gpu_id) and int(gpu_id) != 0:
            print(f"[foreign-scheduler] note: --gpu-id {ns.gpu_id} is the card's ordinal in its namespace; the process sees one card (cuda:{gpu_id})", file=sys.stderr, flush=True)
        partner_without_tokenizer(server_args, tp_rank)
        if runner is None:
            from flliper.srt.managers.scheduler import run_scheduler_process as runner
        print(f"[foreign-scheduler] rank {tp_rank} starts run_scheduler_process (gpu_id={gpu_id}, pp_rank={pp_rank}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
              f"bdf={ns.bdf or '-'})", file=sys.stderr, flush=True)
    except BaseException as exc:  # noqa: BLE001 -- a static fault: the server learns it on the pipe, the process ends 78
        reason = f"{type(exc).__name__}: {exc}"[:300]
        print(f"[foreign-scheduler] FEHLER (static): {reason}", file=sys.stderr, flush=True)
        _note_fault(ns.tp_rank, f"foreign scheduler entry cannot start: {reason}")
        try:
            pipe.send({"status": "failed", "rank": ns.tp_rank, "reason": f"foreign scheduler entry cannot start: {reason}"})
        finally:
            pipe.close()
        return EXIT_STATIC
    runner(server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank, dp_rank, pipe)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    tree_py = os.path.normpath(os.path.join(here, "..", "..", ".."))   # <tree>/python
    if tree_py not in sys.path:
        sys.path.insert(0, tree_py)
    # torch_memory_saver (``--enable-memory-saver``) lives in its own directory, not in the venv; ``python -I`` ignores PYTHONPATH, so it is added here like v100_rank.py does for the peer
    # (appended: never shadows the venv or the tree); the preload hook itself comes from nvv_c.sh (LD_PRELOAD on this very process)
    tms = os.environ.get("FLLIPER_V100_TMS_DIR", "")
    if tms and os.path.isdir(os.path.join(tms, "torch_memory_saver")) and tms not in sys.path:
        sys.path.append(tms)
        print(f"[foreign-scheduler] TMS dir={tms} preload={'ja' if 'torch_memory_saver' in os.environ.get('LD_PRELOAD', '') else 'nein'}", file=sys.stderr, flush=True)
    a = sys.argv[1:] if argv is None else list(argv)
    if "--template-fd" in a:                                            # not a rank: what the ranks behind this driver are forked from (srt/rank_template.py); returns in none of them
        from flliper.srt import rank_template

        rank_template.serve_exec(int(a[a.index("--template-fd") + 1]), a[a.index("--template-modules") + 1].split(","))
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
