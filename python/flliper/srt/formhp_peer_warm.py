# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112 (review D): the peer's FIRST LAUNCHES happen before its first armed spin, not beside it.

Why. CUDA_MODULE_LOADING is AUTO (lazy, entrypoints/engine.py): the first launch of a kernel loads its module, and that load can wait for the context to drain. Beside a peer's
IDLE armed spin (a persistent kernel waiting for the host's request) it waits for a request that only comes when the load is done -- the lane-P deadlock of formb211 1030_225003.
``formhp_pfcpp.warm_gate`` closed that for libformhp_pf. Two more first launches could still land beside an armed spin once the period-free wait (step E) took away the beat that
used to release it:

  * the C++ swap engine (formhp_swap_engine): it opens on a BACKGROUND thread (build / load / selftest -- the selftest is what launches its SM copy / small / landed kernels);
    a swap job that arrives while it is still opening runs the Python path, and the engine's own first kernels then load next to the spin;
  * the Python swap / lane-P eager paths' torch ops: byte ``index_select`` / ``index_copy_``, H2D / D2H copies, ``where`` + ``isfinite``, ``fill_`` / ``zero_`` / dtype casts.
    A first use of any of them in the swap thread or in lane P is a lazy load of that op's kernel.

formhp-pd-1228, a third one: the card's part in the host card's wide pieces (``formhp_pd_here.rehearse``: a whole part, once, for a model that reads its prompts that way). In start 54 (28.12.) its first
launches came beside a waiting round, and both 3080s stood until that round came, 60 s later. (Beside one stands more than first launches: while such a piece is computed no round waits, ``formhp_pd_help``.)
And a fourth: the card's stage in the pipeline (:func:`pipeline`).

This module runs ONE synchronized warm round for them, in the calling thread, from ``FormhpPeerRuntime.serve_forever`` right after ``warm_gate`` and before lane P starts and before
the first serving round. Module loading is per context, not per thread: what the boot thread loaded, the lane-P thread and the swap thread launch without a load.

Not global EAGER (CUDA_MODULE_LOADING=EAGER would load every module of every library: VRAM per process). What it cannot enumerate: a kernel TEMPLATE
instance that no warm-up and no graph capture ever ran (a Marlin tile config first needed by an eager lane-P window) -- the graph captures' own warm-ups cover the configs of the
captured row counts; anything else is the host's PeerDeadline, named, not released by a beat.

Switch ``FLLIPER_FORMHP_PEER_WARM`` (default ON), bound ``FLLIPER_FORMHP_PEER_WARM_WAIT_S`` (60 s: how long the swap engine's background open is waited for)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger("flliper.formhp.peerwarm")

TAG = "FORMHP-PEER-WARM"


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PEER_WARM", "1")).strip().lower() not in ("0", "false", "off", "no")


def wait_s() -> float:
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_PEER_WARM_WAIT_S", "60")))
    except ValueError:
        return 60.0


def _device_index(device: Any) -> Optional[int]:
    try:
        d = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return None
    if d.type != "cuda":
        return None
    return int(d.index) if d.index is not None else int(torch.cuda.current_device())


def _free_mib(dev: int) -> Optional[float]:
    """Driver free memory of ``cuda:dev`` in MiB (cudaMemGetInfo, no NVML), None when unreadable. Never raises."""
    try:
        with torch.cuda.device(dev):
            free, _tot = torch.cuda.mem_get_info()
        return round(float(free) / (1 << 20), 1)
    except Exception:  # noqa: BLE001
        return None


def wait_swap_engine(dev: int, timeout_s: float) -> str:
    """Make sure the swap engine of ``cuda:dev`` has opened (its selftest launched its kernels) before the first armed spin: start the background open if nobody did, join it for at
    most ``timeout_s``. -> "ready" | "late" (still opening after the bound: its jobs run the Python path, its kernels load later -- named) | "off" | "failed"."""
    try:
        from flliper.srt.layers.moe import formhp_swap_engine as se
    except Exception:  # noqa: BLE001
        return "off"
    if not se.enabled():
        return "off"
    key = ("cuda", int(dev))
    if key in se._ENGINES:
        return "ready"
    if key in se._FAILED:
        return "failed"
    th = se._start(key) or se._OPENING.get(key)
    if th is not None:
        th.join(timeout_s)
    if key in se._ENGINES:
        return "ready"
    if key in se._FAILED:
        return "failed"
    return "late"


def torch_ops(device: Any) -> List[str]:
    """One synchronized pass of the torch ops the Python swap / lane-P eager paths use, on ``device`` (any device: the CPU test runs the same list). Returns the groups run."""
    d = torch.device(device)
    done: List[str] = []
    is_cuda = d.type == "cuda"
    stream = torch.cuda.Stream(device=d) if is_cuda else None
    ctx = torch.cuda.stream(stream) if is_cuda else _Null()
    with ctx:
        b = torch.zeros(4096, dtype=torch.uint8, device=d)
        idx = torch.arange(16, dtype=torch.int64, device=d)
        # byte gathers / scatters (formhp_swap_cascade: dtype-agnostic index_select / index_copy_ on uint8 views)
        g = b.index_select(0, idx)
        b.index_copy_(0, idx, g.clone())
        b.view(-1, 64).index_select(0, idx[:4])
        done.append("bytes_index")
        # H2D / D2H (pinned when CUDA) and D2D
        host = torch.zeros(4096, dtype=torch.uint8, pin_memory=is_cuda)
        b.copy_(host, non_blocking=is_cuda)
        host.copy_(b, non_blocking=is_cuda)
        b.clone()
        done.append("bytes_copy")
        # the exact-scale NaN rule: where + isfinite + dtype casts on float32 columns
        f = torch.zeros(64, dtype=torch.float32, device=d)
        torch.where(torch.isfinite(f), f.to(torch.float32), torch.zeros_like(f))
        v = torch.zeros(64, dtype=torch.float32, device=d)
        v.index_copy_(0, idx[:4], f[:4])
        done.append("where_isfinite")
        # fills, zeros and casts across the dtypes of the expert / scale / index tensors
        for dt in (torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64, torch.uint8):
            t = torch.empty(32, dtype=dt, device=d)
            t.fill_(0)
            t.zero_()
            t.to(torch.float32).to(dt)
            torch.cat([t, t])
        done.append("fill_zero_cast")
        if is_cuda:
            torch.cuda.current_stream(d).synchronize()
    return done


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> bool:
        return False


def pipeline(rank: Optional[int], dev: int) -> Optional[str]:
    """The card's stage in the pipeline of long prompts (``formhp_pd_stage``), a whole prompt for nobody, for whatever model has one: every partner card comes through here, a V100 (a rank of the world like the others) too.
    -> None = no pipeline here, "" = done, else why the card is no stage. Never raises."""
    if rank is None:
        return None
    try:
        from flliper.srt import formhp_pd_stage, formhp_pd_tools

        if not formhp_pd_tools.level():
            return None
        from flliper.srt.runtime_context import get_server_args

        return formhp_pd_stage.rehearse() if formhp_pd_tools.wanted_here(str(get_server_args().model_path), int(rank), torch.device("cuda", dev)) else None
    except Exception as exc:  # noqa: BLE001 -- the host hears that there is no service, and long prompts go another way
        logger.warning("%s the card's stage: %s: %s", TAG, type(exc).__name__, exc)
        return f"{type(exc).__name__}: {exc}"


def warm_first_launches(device: Any = None, *, who: str = "", rank: Optional[int] = None) -> Dict[str, Any]:
    """Call ONCE per peer process from ``serve_forever``, before lane P starts and before the first armed spin. Never raises (a failure is named and the peer serves on).
    -> {"state": "off" | "no-cuda" | "warm" | "failed", "swap": ..., "ops": [...], "wide": ..., "stage": ..., "ms": ...}. ``rank`` = the card's in the world (0 = the host)."""
    st: Dict[str, Any] = {"state": "off", "swap": None, "ops": [], "wide": None, "stage": None, "ms": 0.0}
    if not enabled():
        return st
    dev = _device_index(device)
    if dev is None or not torch.cuda.is_available():
        st["state"] = "no-cuda"
        return st
    t0 = time.perf_counter()
    free0 = _free_mib(dev)
    try:
        st["swap"] = wait_swap_engine(dev, wait_s())
        with torch.cuda.device(dev):
            st["ops"] = torch_ops(torch.device("cuda", dev))
            from flliper.srt import formhp_pd_here

            st["wide"] = formhp_pd_here.rehearse()
            if st["wide"] is not None:
                st["ops"] = st["ops"] + ["wide_piece" if not st["wide"] else "wide_piece:FAILED"]
            st["stage"] = pipeline(rank, dev)
            if st["stage"] is not None:
                st["ops"] = st["ops"] + ["stage" if not st["stage"] else "stage:FAILED"]
        st["state"] = "warm"
    except Exception as exc:  # noqa: BLE001 -- named; the peer serves on (the first launches may then load lazily next to a spin)
        st["state"] = "failed"
        logger.warning("%s %s: the warm round failed (%s: %s) -- the first launches of the swap / lane-P paths load lazily; a stuck one shows as the host's PeerDeadline", TAG,
                       who, type(exc).__name__, exc)
    st["ms"] = (time.perf_counter() - t0) * 1e3
    free1 = _free_mib(dev)
    st["free_before_mib"], st["free_after_mib"] = free0, free1
    st["delta_mib"] = None if (free0 is None or free1 is None) else round(free0 - free1, 1)
    logger.info("%s %s: state=%s swap_engine=%s ops=%s ms=%.1f free_mib_before=%s after=%s delta_mib=%s (driver free memory, cudaMemGetInfo: NVML-free; the warm round's cost to be booked) module_loading=%s (one synchronized round of the swap engine's open + the swap / lane-P torch ops, BEFORE lane P and the "
                "first armed spin; FLLIPER_FORMHP_PEER_WARM=0 = off)", TAG, who, st["state"], st["swap"], ",".join(st["ops"]) or "-", st["ms"], free0 if free0 is not None else "-",
                free1 if free1 is not None else "-", st["delta_mib"] if st["delta_mib"] is not None else "-", os.environ.get("CUDA_MODULE_LOADING", "-"))
    if st["swap"] == "late":
        logger.warning("%s %s: the swap engine is still opening after %.0f s -- its first kernels will load next to an armed spin (the host's PeerDeadline is the only witness)", TAG, who,
                       wait_s())
    return st
