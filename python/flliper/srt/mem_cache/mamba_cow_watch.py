"""MAMBA-COW-WATCH (formhp-cacheback3-1111): a LAGGED, sync-free witness for the index a mamba state copy reads.

hf6g died (gpucore.1021): ``at::native::index_elementwise_kernel<128,4,gpu_index_kernel<index_kernel_impl<OpaqueType<2>>>>`` with an assertion,
grid 4156107, N = 1 105 920 = 30720 x 36, ONE index over a dimension of 170 -- the conv-state gather ``t[:, src]`` of ``MambaPool.copy_from`` / the prefix-resume
COW over all 36 layers, a single source slot outside [0, 170). The index value itself is not in the dump. This module names it next time.

At the copy's plan (the scheduler thread, the COW collect, and ``MambaPool.copy_from``) the index tensors are copied ``non_blocking`` into a small ring of
PINNED host buffers and an event is recorded behind the copy; nothing waits. The next capture (or ``poll()``) reads every entry whose event has completed
(``event.query()``, never a wait) and writes ONE named line per out-of-range value: kind, which (src / dst), rid, node id, value, pool rows, the setting path (the
caller chain at the place that set the source) -- never hidden, never changed: the copy runs as before (this cannot beat the FIRST assertion; it names the
path for the case that repeats). A ring slot whose event is not done is not reused (the capture is dropped and counted). CPU tensors are checked at once.
``FLLIPER_MAMBA_COW_WATCH=0``: off (default on)."""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
from typing import Any, Deque, List, Optional, Sequence

from flliper.srt.mem_cache.home_stream import FRAME

logger = logging.getLogger(__name__)

RING = 16
CAP = 4096
_LOCK = threading.Lock()
_RING: List[dict] = []
_PENDING: Deque[dict] = collections.deque()
_STAT = {"captured": 0, "dropped": 0, "checked": 0, "bad": 0}


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_MAMBA_COW_WATCH", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def caller_chain(n: int = 6, skip: int = 1) -> str:
    """The first ``n`` function names above ``skip`` frames, inner < outer (names only: no source, no I/O)."""
    out: List[str] = []
    try:
        f = sys._getframe(skip + 1)
        while f is not None and len(out) < n:
            if f.f_code is not FRAME:
                out.append(f.f_code.co_name)
            f = f.f_back
    except Exception:  # noqa: BLE001
        pass
    return "<".join(out) or "-"


#: copies of a state that a load was still bringing (since the start), and those of them whose load had not ended when the pass was made
WAITS = {"n": 0, "open": 0}


def note_on_its_way(reqs: Sequence[Any], tree: Any) -> int:
    """How many of these requests copy a state that is on its way out of host RAM: another request asked for the same beginning, in this pass or in the one in front of it. The copy waits for the
    load on the card (HybridReqToTokenPool.wait_for_hicache_load_complete); here it is only counted, nobody waits. One line for each of the first eight, then at every power of two."""
    loads = getattr(tree, "ongoing_load_back", None)
    hit = [r for r in reqs if getattr(getattr(r, "last_node", None), "id", None) in loads] if loads else []
    for r in hit:
        node = r.last_node.id
        acks = getattr(getattr(tree, "cache_controller", None), "ack_load_queue", None) or ()
        still = any(node in a.node_ids and not a.finish_event.query() for a in acks)
        WAITS["n"] += 1
        WAITS["open"] += int(still)
        n = WAITS["n"]
        if n <= 8 or n & (n - 1) == 0:
            logger.info("STATE-COPY-WAITS n=%d open=%d rid=%s node=%s: another request is loading the same beginning out of host RAM; this one's copy of the state waits for it on the card (open = the load had not ended "
                        "when the pass was made)", n, WAITS["open"], str(getattr(r, "rid", "?"))[:16], node)
    return len(hit)


def _slot(dev: Any) -> Optional[dict]:
    import torch

    for s in _RING:
        if s["dev"] == dev and s["free"]:
            return s
    if len(_RING) < RING:
        from flliper.srt.formhp_capture_gate import gated_pin_if

        s = {"dev": dev, "buf": gated_pin_if(dev != "cpu", torch.empty, CAP, dtype=torch.int64, what="mamba_cow_watch"), "ev": None, "free": True}
        _RING.append(s)
        return s
    for s in _RING:   # reuse only a slot whose event has completed
        if s["free"] or s["ev"] is None or s["ev"].query():
            return s
    return None


def _check(entry: dict) -> int:
    vals = entry["buf"][: entry["n"]].tolist()
    bad = 0
    _STAT["checked"] += len(vals)
    lo, hi = 0, int(entry["pool"])
    for i, v in enumerate(vals):
        if lo <= int(v) < hi:
            continue
        bad += 1
        m = entry["meta"][i] if i < len(entry["meta"]) else ("-", "-", "-")
        which = entry["which"][i] if i < len(entry["which"]) else "?"
        _STAT["bad"] += 1
        logger.error(
            "MAMBA-COW-WATCH BAD kind=%s which=%s rid=%s node=%s value=%d set_host=%s pool_rows=%d via=%s set_via=%s (set_host = the id(s) the node had when it was SET, "
            "read from the set-time pinned copy: equal to value and out of range = set wrongly (H1, see MAMBA-ID-GUARD); in range = changed after the set (H2); '-' = not known. A state copy READS an index outside [0, %d): the gather "
            "t[:, idx] over the conv state asserts -- hf6g gpucore.1021; this line names the path, the copy is unchanged)",
            entry["kind"], which, m[0], m[1], int(v), (m[3] if len(m) > 3 else "-"), hi, entry["via"], m[2], hi)
    return bad


def poll() -> int:
    """Read every completed capture (never waits). Returns the bad values found."""
    try:   # formhp-mamba-id-1112: the set-time guard's finished copies are judged wherever this poll runs (its ring slots come back)
        from flliper.srt.mem_cache import mamba_id_guard as _mig

        _mig.poll()
    except Exception:  # noqa: BLE001
        pass
    bad = 0
    with _LOCK:
        keep: Deque[dict] = collections.deque()
        while _PENDING:
            e = _PENDING.popleft()
            ev = e["slot"]["ev"]
            if ev is not None and not ev.query():
                keep.append(e)
                continue
            bad += _check(e)
            e["slot"]["free"] = True
        _PENDING.extend(keep)
    return bad


def capture(kind: str, pool_rows: int, tensors: Sequence[Any], meta: Optional[Sequence[tuple]] = None, which: Optional[Sequence[str]] = None,
            via: str = "-") -> bool:
    """Queue one lagged check of ``tensors`` (1-D int index tensors, concatenated in order; ``meta[i]`` = (rid, node id, set_via) and ``which[i]`` =
    'src'/'dst' per element). Returns True when queued/checked. Never raises, never syncs."""
    if not enabled():
        return False
    try:
        import torch

        ts = [t.reshape(-1) for t in tensors if t is not None and torch.is_tensor(t) and t.numel()]
        if not ts:
            return False
        n = sum(int(t.numel()) for t in ts)
        if n > CAP:
            _STAT["dropped"] += 1
            return False
        cat = ts[0] if len(ts) == 1 else torch.cat(ts)
        with _LOCK:
            poll_needed = bool(_PENDING)
        if poll_needed:
            poll()
        k = _STAT["captured"] = _STAT["captured"] + 1
        if cat.device.type == "cpu":
            _check({"buf": cat.to(torch.int64), "n": n, "pool": pool_rows, "meta": list(meta or []), "which": list(which or []), "kind": kind, "via": via})
            return True
        with _LOCK:
            slot = _slot(str(cat.device))
            if slot is None:
                _STAT["dropped"] += 1
                return False
            slot["free"] = False
            slot["buf"][:n].copy_(cat.to(torch.int64), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            slot["ev"] = ev
            _PENDING.append({"slot": slot, "buf": slot["buf"], "n": n, "pool": pool_rows, "meta": list(meta or []), "which": list(which or []),
                             "kind": kind, "via": via})
        if k == 1 or k % 2048 == 0:
            logger.info("MAMBA-COW-WATCH captured=%d dropped=%d checked=%d bad=%d (lagged, sync-free: pinned copy + event, read when the event is done)",
                        k, _STAT["dropped"], _STAT["checked"], _STAT["bad"])
        return True
    except Exception:  # noqa: BLE001 -- an instrument
        return False
