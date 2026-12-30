"""FORMHP-SEGCENSUS: who makes the host rank's allocator cache creep (230t: reserved +96/+98/+100 MiB steps at a flat ``allocated``, identical 640-row chunks).

At the end of a prefill chunk window (``vram_peak_window._close``, rank 0) the step of ``reserved`` since the last window is compared with the step of ``allocated``: reserved
up by >= ``FLLIPER_FORMHP_SEGCENSUS_STEP_MIB`` (40) while allocated moved by <= ``..._FLAT_MIB`` (30) is a creep step. A step takes ONE lightweight allocator snapshot
(``formhp_chunk_fit._segments_snapshot``: ``memory_snapshot(include_traces=False)``, 3.5-4.5 ms in the 230t CHUNK-ROOM lines) and prints the segments that are NEW since the last
census, by stream, with their sizes and how much of them is in use now::

    FORMHP-SEGCENSUS step=+98 MiB alloc=+0 MiB new_segments=1 bytes=98 MiB by_stream={main:0,0x7f..:98} sizes=[98] pools=default:98,private:0 active=0 free=98 gone=0/0 MiB total=412 snap_ms=3.9

Read only: no device memory is allocated or freed, nothing throws into the forward, at most one line per ``FLLIPER_FORMHP_SEGCENSUS_MIN_S`` (10) s (30 s once a snapshot cost more than 15 ms).
``FLLIPER_FORMHP_SEGCENSUS=0`` switches it off (default on). ``main`` = the stream the calling (scheduler) thread has current."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEGCENSUS"
MIB = float(1 << 20)
_ST: Dict[str, Any] = {"prev_a": None, "prev_r": None, "known": None, "last_t": -1e18, "slow": False, "n": 0, "lines": 0, "off": None, "main_stream": None}


def _env():
    try:
        from flliper.srt.environ import envs

        return (bool(envs.FLLIPER_FORMHP_SEGCENSUS.get()), float(envs.FLLIPER_FORMHP_SEGCENSUS_MIN_S.get()),
                float(envs.FLLIPER_FORMHP_SEGCENSUS_STEP_MIB.get()), float(envs.FLLIPER_FORMHP_SEGCENSUS_FLAT_MIB.get()))
    except Exception:  # noqa: BLE001 -- the env layer is not up: the defaults
        return True, 10.0, 40.0, 30.0


def creep_step(prev_a: Optional[int], prev_r: Optional[int], a: int, r: int, step_mib: float, flat_mib: float) -> bool:
    """Reserved up by >= step while allocated is flat (both in bytes)."""
    if prev_a is None or prev_r is None:
        return False
    return (r - prev_r) >= step_mib * MIB and abs(a - prev_a) <= flat_mib * MIB


def summarize(segs: List[dict], known: Optional[Dict[int, int]], main_stream: Optional[int], device: Optional[int] = None,
              side_stream: Optional[int] = None) -> Tuple[dict, Dict[int, int]]:
    """Diff the segment list against ``known`` (address -> total_size of the last census). Returns (summary, new known map). O(segments).
    ``device``: only the segments of that device count (a snapshot lists every device of the process). ``side_stream``: the calling thread's
    stream when it is NOT the scheduler's main thread -- a segment on it is named ``side`` (never ``main``)."""
    cur: Dict[int, int] = {}
    new: List[dict] = []
    for s in segs:
        try:
            if device is not None and int(s.get("device", device)) != int(device):
                continue
            addr = int(s.get("address", 0)); size = int(s.get("total_size", 0))
        except (TypeError, ValueError):
            continue
        cur[addr] = size
        if known is not None and (addr not in known or known[addr] != size):
            new.append(s)
    gone = [(a, sz) for a, sz in (known or {}).items() if a not in cur or cur[a] != sz]
    by_stream: Dict[str, int] = {}
    pools = {"default": 0, "private": 0}
    active = free = 0
    for s in new:
        size = int(s.get("total_size", 0))
        st = s.get("stream", None)
        if st is not None and main_stream is not None and int(st) == int(main_stream):
            key = "main"
        elif st is not None and side_stream is not None and int(st) == int(side_stream):
            key = "side"
        else:
            key = "0x%x" % int(st) if st is not None else "?"
        by_stream[key] = by_stream.get(key, 0) + size
        pid = s.get("segment_pool_id", (0, 0))
        pools["default" if (not pid or tuple(pid) == (0, 0)) else "private"] += size
        act = int(s.get("active_size", 0) or 0)
        active += act; free += size - act
    out = {"n_new": len(new), "bytes": sum(int(s.get("total_size", 0)) for s in new), "by_stream": by_stream,
           "sizes": sorted((int(s.get("total_size", 0)) for s in new), reverse=True)[:8], "pools": pools, "active": active, "free": free,
           "gone_n": len(gone), "gone_bytes": sum(sz for _a, sz in gone), "total": len(cur), "baseline": known is None}
    return out, cur


def format_line(step: int, dalloc: int, summ: dict, snap_ms: float) -> str:
    m = lambda x: "%.0f" % (x / MIB)   # noqa: E731
    return ("%s step=%+d MiB alloc=%+d MiB new_segments=%d bytes=%s MiB by_stream={%s} sizes=[%s] pools=default:%s,private:%s active=%s free=%s gone=%d/%s MiB total=%d snap_ms=%.1f"
            % (MARK, step // (1 << 20), dalloc // (1 << 20), summ["n_new"], m(summ["bytes"]), ",".join("%s:%s" % (k, m(v)) for k, v in sorted(summ["by_stream"].items())),
               ",".join(m(x) for x in summ["sizes"]), m(summ["pools"]["default"]), m(summ["pools"]["private"]), m(summ["active"]), m(summ["free"]),
               summ["gone_n"], m(summ["gone_bytes"]), summ["total"], snap_ms))


def _disable(why: str) -> None:
    """Off for the process, named once."""
    if _ST["off"] is None:
        _ST["off"] = why
        logger.info("%s off for this process: %s", MARK, why)


def _has_fast_snapshot() -> bool:
    try:
        import inspect

        import torch

        return "include_traces" in inspect.signature(torch.cuda.memory_snapshot).parameters
    except Exception:  # noqa: BLE001
        return False


def _take() -> Optional[List[dict]]:
    """The lightweight snapshot only. The FULL one (``FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST=0``, or a torch without ``include_traces``) lists the allocation-history
    ring FORMHP-OWED-ALLOC fills (218-492 ms): no census then, named once."""
    from flliper.srt import formhp_chunk_fit as cf

    if not cf.room_snapshot_fast_on():
        _disable("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST=0: the allocator snapshot would be the full one (218-492 ms with the history ring)")
        return None
    if not _has_fast_snapshot():
        _disable("this torch has no memory_snapshot(include_traces=False): the snapshot would be the full one")
        return None
    segs, mode = cf._segments_snapshot()
    if mode == "full":   # nemochonk-1222: a list kept from an earlier read (side / same / kept) is a light one too
        _disable("the snapshot came back in the full mode")
        return None
    return segs


def _streams() -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """(main stream, side stream, current device). The scheduler's main thread's current stream is remembered the first time it calls; a call from any other
    thread (the side lane) reports its own current stream as ``side``."""
    try:
        import threading

        import torch

        cur = int(torch.cuda.current_stream().cuda_stream)
        dev = int(torch.cuda.current_device())
        if threading.current_thread() is threading.main_thread():
            if _ST["main_stream"] is None:
                _ST["main_stream"] = cur
            return _ST["main_stream"], None, dev
        return _ST["main_stream"], cur, dev
    except Exception:  # noqa: BLE001
        return _ST["main_stream"], None, None


def note(allocated: Optional[int], reserved: Optional[int], phase: str, rank: Any, now: Optional[float] = None, take=None, log=None) -> Optional[str]:
    """Called at a window end with the allocator's allocated / reserved bytes. Returns the printed line (tests) or None. Never raises."""
    try:
        if phase != "chunk" or allocated is None or reserved is None or allocated < 0 or reserved < 0:
            return None
        try:
            if int(rank) != 0:
                return None
        except (TypeError, ValueError):
            return None
        on, min_s, step_mib, flat_mib = _env()
        if not on or _ST["off"] is not None:
            return None
        a, r = int(allocated), int(reserved)
        pa, pr = _ST["prev_a"], _ST["prev_r"]
        _ST["prev_a"], _ST["prev_r"] = a, r
        t = time.monotonic() if now is None else float(now)
        if take is None and _ST["main_stream"] is None:
            _streams()   # remember the main thread's stream at its first window
        if _ST["known"] is None:
            # baseline once (first chunk window of the process): one snapshot, no line
            segs = (take or _take)()
            if segs is None:
                return None
            _ST["known"] = summarize(segs, None, None, _streams()[2] if take is None else None)[1]
            return None
        if not creep_step(pa, pr, a, r, step_mib, flat_mib):
            return None
        if t - _ST["last_t"] < (30.0 if _ST["slow"] else min_s):
            return None
        _ST["last_t"] = t
        t0 = time.perf_counter()
        segs = (take or _take)()
        snap_ms = (time.perf_counter() - t0) * 1e3
        if segs is None:
            return None
        _ST["slow"] = snap_ms > 15.0
        ms, ss, dev = _streams() if take is None else (None, None, None)
        summ, _ST["known"] = summarize(segs, _ST["known"], ms, dev, ss)
        line = format_line(r - pr, a - pa, summ, snap_ms)
        (log or logger.info)("%s", line)
        _ST["lines"] += 1
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a forward
        try:
            logger.debug("%s skipped: %r", MARK, exc)
        except Exception:  # noqa: BLE001
            pass
        return None
