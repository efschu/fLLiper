# SPDX-License-Identifier: Apache-2.0
"""FORMHP-EXPANDABLE (§100, Fix 2): torch's own ``expandable_segments`` switched on AFTER the boot's allocations, with a boot self-test.

Why: the general pool of the 5090 is fragmented (230ej 1133 MiB free with 22 wholly free, 230v5h 589 MiB with 0 wholly free, largest block 82 MiB against a 116 MiB request):
big segments are split by small long-lived blocks and ``empty_cache`` returns only wholly free segments. Under ``expandable_segments:True`` a segment is a growing virtual range
whose free PAGES ``empty_cache`` unmaps and whose blocks never pin a whole fixed-size segment (the OOM text of torch itself recommends it). Ready-made: PyTorch (BSD-3).

Why after the boot: ``torch_memory_saver`` refuses ``expandable_segments`` by an env check at its start, and the boot's arenas / tag pools / graph captures are made with the fixed
segments. The setting is therefore flipped at run time (``torch.cuda.memory._set_allocator_settings``) once, at the first serve self-test of the host card -- after the saver
regions and captures of the boot; only NEW segments are expandable, existing ones stay. Before every later saver region (:func:`suspended`, hooked into the adapter's
``region`` / ``region_config`` / ``cuda_graph``) it is switched off and restored after.

Self-test (the host's current device, once, under the capture gate): the setting takes effect (a fresh 32 MiB block sits in an expandable segment); a CUDA graph captured into a private
pool replays; an allocation routed into a ``torch.cuda.MemPool`` works; a ``torch_memory_saver`` region allocates (only when the saver hook is preloaded); a new tensor can be
shared over CUDA IPC (the barlink / BAR1 and peer paths). Any probe that fails switches it OFF again, NAMED (``FORMHP-EXPANDABLE OFF probe=... reason=...``), and the boot goes on.

Under expandable segments torch's ``reserved`` is a VIRTUAL extent (observed 36910 MiB on a 32607 MiB card, phase_flip_spill.py), so the ledger's reserved-derived split reads
are marked not comparable (the ledger's ``used`` is the driver's free bytes: physical), and the pool census counts the free bytes of expandable segments as returnable.

Switch ``FLLIPER_FORMHP_EXPANDABLE_AFTER_BOOT`` (default ON; 0 = never). FEATURE-EFFECT ``expandable``: 1 = on, 0 = off by probe / switch (named).

THE FIXED SEGMENTS OF THE BOOT (qwen-1225). Torch packs requests of 1 to 10 MiB into fixed segments of 20 MiB, stream by stream; the ones with a live block stay for good. On the Qwen's 5090 they were 48 at the
end of the boot and 48 a quarter of an hour later, 431 of their 960 MiB free, and 12 MiB each would hold the same blocks in 276 MiB less. ``PYTORCH_ALLOC_CONF=large_segment_size_mb:12`` (torch 2.11 on) sets
that size, but the same figure is the piece a GROWING segment is mapped in: a wide pass would ask the driver for 104 to 156 pieces instead of 62 to 94. So the size a start asks for holds while segments are
fixed ones, and with the growing ones torch's own comes back (:func:`settings`). Without the variable nothing changes.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-EXPANDABLE"
ENV = "FLLIPER_FORMHP_EXPANDABLE_AFTER_BOOT"
STATE: Dict[str, Any] = {"tried": False, "active": False, "off_reason": "", "suspended": 0, "probes": {}}
_LOCK = threading.RLock()


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def active() -> bool:
    return bool(STATE["active"])


#: torch's name for the fixed segments that requests of 1 to 10 MiB share, and its own size of them (MiB)
SEGMENT_KEY, TORCH_SEGMENT_MIB = "large_segment_size_mb", 20


def pack_mib(env: Optional[Dict[str, str]] = None) -> int:
    """The size of those segments as this process was started with, in MiB. (Torch reads both names, the unified one last; it refuses 10 or less and a key it does not know by name, at the first allocation.)"""
    e, size = os.environ if env is None else env, TORCH_SEGMENT_MIB
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        for word in str(e.get(name, "") or "").split(","):
            key, _, value = word.partition(":")
            if key.strip() == SEGMENT_KEY and value.strip().isdigit():
                size = int(value)
    return size


def settings(on: bool, pack: Optional[int] = None) -> str:
    """What torch is told: growing segments, mapped in torch's own pieces, or fixed ones in the size the start asked for."""
    size = pack_mib() if pack is None else int(pack)
    word = "expandable_segments:" + ("True" if on else "False")
    return word if size == TORCH_SEGMENT_MIB else f"{word},{SEGMENT_KEY}:{TORCH_SEGMENT_MIB if on else size}"


def _set(on: bool) -> None:
    import torch

    torch.cuda.memory._set_allocator_settings(settings(on))


# ---------------------------------------------------------------------------------------------------------------------------
# probes: each returns None (ok) / "not tested: <why>" (a named skip, not a failure) or raises
# ---------------------------------------------------------------------------------------------------------------------------
def _probe_takes_effect(torch: Any, dev: Any) -> Optional[str]:
    # on a stream of its own. A free block of 32 MiB that the boot left on the current one serves the request first, wherever the next segment comes from: some boots of the Qwen said
    # "did not take effect" for that and went on with fixed segments
    with torch.cuda.stream(torch.cuda.Stream(device=dev)):
        t = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    try:
        ptr = t.data_ptr()
        for seg in torch.cuda.memory_snapshot():
            if int(seg["address"]) <= ptr < int(seg["address"]) + int(seg["total_size"]):
                if not seg.get("is_expandable"):
                    raise RuntimeError("a fresh 32 MiB block sits in a fixed segment: the setting did not take effect")
                return None
        raise RuntimeError("the probe block is in no segment of the snapshot")
    finally:
        del t


def _probe_graph_pool(torch: Any, dev: Any) -> Optional[str]:
    x = torch.zeros(1 << 16, device=dev)
    g = torch.cuda.CUDAGraph()
    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(g, pool=pool, stream=side, capture_error_mode="thread_local"):
        y = x + 1.0
    g.replay()
    torch.cuda.current_stream().synchronize()
    if float(y[0].item()) != 1.0:
        raise RuntimeError("the graph replay in a private pool gave a wrong value")
    del g, y, x
    return None


def _probe_mem_pool(torch: Any, dev: Any) -> Optional[str]:
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        a = torch.empty(4 << 20, dtype=torch.uint8, device=dev)
    del a
    return None


def _probe_saver(torch: Any, dev: Any) -> Optional[str]:
    if "torch_memory_saver" not in str(os.environ.get("LD_PRELOAD", "")):
        return "not tested: torch_memory_saver hook not preloaded in this process"
    import torch_memory_saver as tms  # noqa: F401

    with tms.torch_memory_saver.region(tag="formhp-expandable-probe"):
        a = torch.empty(4 << 20, dtype=torch.uint8, device=dev)
    del a
    return None


def _probe_ipc(torch: Any, dev: Any) -> Optional[str]:
    t = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
    try:
        t.untyped_storage()._share_cuda_()
    finally:
        del t
    return None


# 07.11. (230v5m host death, SIGSEGV in torch.cuda.graphs.capture_end <- _probe_graph_pool <- activate_after_boot <- the ledger's selftest
# thread; tracefs: sig=11 in the kvstream monitor thread): the runtime probe set must NOT capture a CUDA graph -- it runs in a side thread while the
# serving threads launch and query on their own streams, and a capture concurrent with them is not safe. _probe_graph_pool stays for tests only.
PROBES: List[Tuple[str, Callable[[Any, Any], Optional[str]]]] = [
    ("takes_effect", _probe_takes_effect), ("mem_pool", _probe_mem_pool),
    ("saver_region", _probe_saver), ("ipc", _probe_ipc),
]


def _off(probe: str, reason: str, set_fn: Callable[[bool], None]) -> None:
    try:
        set_fn(False)
    except Exception as exc:  # noqa: BLE001 -- the setting stays as it is, named
        reason += f" (and switching back failed: {type(exc).__name__}: {exc})"
    STATE.update(active=False, off_reason=f"{probe}: {reason}")
    logger.warning("%s OFF probe=%s reason=%s (the boot self-test of §100: expandable_segments is switched back to False; the boot goes on with fixed segments; "
                   "%s=0 = never tried)", MARK, probe, reason[:300], ENV)
    _fe(0)


def _fe(v: int) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register("expandable", "expandable_segments_active", 1.0, 1.0, cost="none: one allocator setting at the first serve self-test", lower_is_better=False,
                    physics_src="1 = on after the probes, 0 = off (named)")
        fe.observe("expandable", float(v))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def activate_after_boot(device: Any = None, *, set_fn: Optional[Callable[[bool], None]] = None, probes: Optional[List[Tuple[str, Callable[[Any, Any], Optional[str]]]]] = None,
                        torch_mod: Any = None) -> bool:
    """Once per process: switch expandable segments on and grade the probes; True = stays on. Never raises."""
    with _LOCK:
        if STATE["tried"]:
            return bool(STATE["active"])
        STATE["tried"] = True
        if not enabled():
            STATE["off_reason"] = f"{ENV}=0"
            logger.info("%s not tried (%s=0)", MARK, ENV)
            _fe(0)
            return False
        sf = set_fn or _set
        try:
            torch = torch_mod
            if torch is None:
                import torch  # noqa: PLC0415

            if not torch.cuda.is_available():
                STATE["off_reason"] = "no cuda"
                return False
            dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
            sf(True)
        except Exception as exc:  # noqa: BLE001
            _off("set", f"{type(exc).__name__}: {exc}", sf if set_fn else _set)
            return False
        gate = None
        try:
            from flliper.srt.formhp_capture_gate import CAPTURE_GATE

            gate = CAPTURE_GATE.capture()
        except Exception:  # noqa: BLE001 -- no gate: the probes run bare
            gate = None
        results: Dict[str, str] = {}
        try:
            with (gate if gate is not None else contextlib.nullcontext()):
                for name, fn in (probes if probes is not None else PROBES):
                    try:
                        r = fn(torch, dev)
                    except Exception as exc:  # noqa: BLE001
                        STATE["probes"] = dict(results, **{name: "FAIL"})
                        _off(name, f"{type(exc).__name__}: {str(exc)[:200]}", sf)
                        return False
                    results[name] = "ok" if r is None else str(r)
        except Exception as exc:  # noqa: BLE001 -- the gate itself (busy writer): named, off
            _off("capture_gate", f"{type(exc).__name__}: {exc}", sf)
            return False
        STATE.update(active=True, off_reason="", probes=results)
        _fe(1)
        _say_packed(torch, dev)
        logger.info("%s ON after the boot: expandable_segments:True for every NEW segment (existing ones stay), probes %s; suspended around every later torch_memory_saver region; "
                    "torch's reserved is a VIRTUAL extent from here (ledger split reads marked, census counts expandable free as returnable); %s=0 = never; FEATURE-EFFECT expandable "
                    "(A/B: the next boot with the switch off)", MARK, ", ".join(f"{k}={v}" for k, v in results.items()), ENV)
        return True


def packed(segments: Any, device: Optional[int] = None) -> Dict[int, int]:
    """Pure: {MiB: how many} of the fixed segments of more than 2 and at most 20 MiB whose live blocks are all smaller than 10 MiB: what requests of 1 to 10 MiB share, whoever asked."""
    out: Dict[int, int] = {}
    for seg in segments or ():
        if seg.get("is_expandable") or (device is not None and int(seg.get("device", device)) != int(device)):
            continue
        live = [int(b.get("size", 0) or 0) for b in seg.get("blocks") or () if b.get("state") != "inactive"]
        size = int(seg.get("total_size", 0) or 0) >> 20
        if live and 2 < size <= TORCH_SEGMENT_MIB and max(live) < 10 << 20:
            out[size] = out.get(size, 0) + 1
    return out


def _say_packed(torch: Any, dev: Any) -> None:
    """The size the boot's small segments really have, counted, beside the one the start asked for."""
    try:
        got = packed(torch.cuda.memory_snapshot(), getattr(dev, "index", None))
        ask = pack_mib()
        logger.info("%s PACKED requests of 1 to 10 MiB lie in %s (asked for: %s); a growing segment is mapped %d MiB at a time from here on", MARK,
                    ", ".join(f"{n} fixed segments of {m} MiB" for m, n in sorted(got.items(), key=lambda x: -x[1])) or "no fixed segment",
                    f"{ask} MiB, {SEGMENT_KEY}" if ask != TORCH_SEGMENT_MIB else f"nothing, torch's own {ask} MiB", TORCH_SEGMENT_MIB)
    except Exception as exc:  # noqa: BLE001 -- a line, never the boot
        logger.info("%s PACKED not counted (%s: %s)", MARK, type(exc).__name__, exc)


@contextlib.contextmanager
def suspended(set_fn: Optional[Callable[[bool], None]] = None) -> Iterator[None]:
    """Around a later saver region: expandable off for the body, restored after (a no-op while it is not active)."""
    if not STATE["active"]:
        yield
        return
    sf = set_fn or _set
    with _LOCK:
        STATE["suspended"] += 1
        first = STATE["suspended"] == 1
    try:
        if first:
            sf(False)
        yield
    finally:
        with _LOCK:
            STATE["suspended"] -= 1
            last = STATE["suspended"] == 0
        if last:
            try:
                sf(True)
            except Exception as exc:  # noqa: BLE001 -- stays off, named
                STATE["active"] = False
                STATE["off_reason"] = f"re-enable after a saver region failed: {type(exc).__name__}: {exc}"
                logger.warning("%s OFF: %s", MARK, STATE["off_reason"])


def reset_for_tests() -> None:
    STATE.update(tried=False, active=False, off_reason="", suspended=0, probes={})
