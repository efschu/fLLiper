"""formhp-pincensus-1126 (280) FORMHP-PIN-CENSUS: WHICH tensors hold torch's pinned host memory in this process.

Z1D66 (b7e98e2b82): the host rank's line "FORMHP-HOSTMEM ... | pinned held=11266 posts=1390" -- 11.3 GiB of page-locked host memory
IN USE (FORMHP-PINCACHE had just released the cached blocks: "held 11395 -> 11265 MiB, bound 6144 MiB") against 1.4 GiB the plan booked;
the host stood at "MemAvailable" 1.5-5.6 GiB of 131.8, the container's cgroup at 83.7 GiB and ~25 GiB more at the root that no cgroup
owns (the driver's page-locked allocations are not charged to one) -- and a pin of 3 MiB failed ("pinned host pool exhausted"), a
64-block stage pass ended and the server with it. The sum was known, the owners were not: nobody could say which buffers they are, on
any rank. This module names them: every live CPU tensor whose storage is page-locked, once per storage, grouped by shape and dtype, with
the allocator's power-of-two block it sits in (torch's CachingHostAllocator rounds every block up: a 3200-MiB parking buffer of a
64-block pass takes a 4096-MiB block, the 2000 MiB of a 40-block pass a 2048-MiB one).

Asked through the switch file: ``FLLIPER_FORMHP_PF2B_PIN_CENSUS=<any new text>`` (formhp_pf2b_switches' poll thread of EVERY rank calls
:func:`log_census` when the value changes). One ``gc.get_objects()`` walk on that thread (a few hundred ms under the interpreter lock:
an instrument for a quiet moment, not a periodic line). Stdlib + torch only."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PIN-CENSUS"
MIB = 1 << 20
SWITCH_ENV = "FLLIPER_FORMHP_PF2B_PIN_CENSUS"


def bucket(nbytes: int) -> int:
    """The block torch's pinned-host allocator hands out for ``nbytes``: the next power of two."""
    n = int(nbytes)
    return 0 if n <= 0 else 1 << (n - 1).bit_length()


def _is_pinned(t: Any) -> bool:
    return bool(t.is_pinned())


def census(objects: Optional[Iterable[Any]] = None, pinned: Callable[[Any], bool] = _is_pinned) -> Dict[str, Any]:
    """-> {"n", "bytes", "bucket_bytes", "groups": {(shape, dtype): [count, bytes, bucket bytes]}} over the live page-locked CPU tensors, each
    storage once (a view of a counted storage is not counted again). ``objects`` / ``pinned``: tests."""
    import torch

    if objects is None:
        import gc

        objects = gc.get_objects()
    seen = set()
    groups: Dict[Tuple[Tuple[int, ...], str], List[int]] = {}
    n = total = btotal = 0
    reg_n = reg_bytes = 0
    for o in objects:
        try:
            if not isinstance(o, torch.Tensor) or o.is_cuda or not pinned(o):
                continue
            st = o.untyped_storage()
            key = int(st.data_ptr())
            if key == 0 or key in seen:
                continue
            seen.add(key)
            nb = int(st.nbytes())
            shape, dt = tuple(int(x) for x in o.shape), str(o.dtype).replace("torch.", "")
            own = _allocator_owned(st)
        except Exception:  # noqa: BLE001 -- an object that cannot be asked is not counted
            continue
        # (280b) only a block of torch's own pinned allocator is rounded up; a mapping somebody registered (the form ring: torch.frombuffer over
        # an mmap + cudaHostRegister) takes exactly its size. Z1D71: "TP1: ... hold 36863 MiB (65536 MiB as the allocator's power-of-two
        # blocks); the allocator holds 0 MiB" -- the ring, counted as if the allocator had cut it.
        b = bucket(nb) if own else nb
        if not own:
            reg_n += 1
            reg_bytes += nb
        g = groups.setdefault((shape, dt), [0, 0, 0])
        g[0] += 1
        g[1] += nb
        g[2] += b
        n += 1
        total += nb
        btotal += b
    return {"n": n, "bytes": total, "bucket_bytes": btotal, "groups": groups, "registered_n": reg_n, "registered_bytes": reg_bytes}


def _allocator_owned(storage: Any) -> bool:
    """Was this storage cut by torch's own allocator (-> rounded up to a power of two when pinned)? A storage over a foreign buffer
    (``torch.frombuffer``, a registered mmap) is not resizable. Unknown = yes (the figure of before)."""
    try:
        return bool(storage.resizable())
    except Exception:  # noqa: BLE001
        return True


def lines(c: Dict[str, Any], top: int = 18) -> List[str]:
    """The census as text: the groups by the block bytes they hold, largest first."""
    out = []
    gs = sorted(c["groups"].items(), key=lambda kv: -kv[1][2])
    for (shape, dt), (cnt, nb, bb) in gs[: int(top)]:
        out.append(f"{bb / MIB:.0f} MiB in blocks ({nb / MIB:.0f} MiB used) = {cnt} x {dt}{list(shape)}")
    rest = gs[int(top):]
    if rest:
        out.append(f"{sum(v[2] for _k, v in rest) / MIB:.0f} MiB in blocks = {sum(v[0] for _k, v in rest)} smaller tensor(s) of {len(rest)} shape(s)")
    return out


def held_bytes() -> int:
    try:
        from flliper.srt import formhp_pin_cache as _pc

        return int(_pc.held_bytes())
    except Exception:  # noqa: BLE001
        return -1


def log_census(tag: str = "-") -> Dict[str, Any]:
    """One census of this process, logged: the head line (the allocator's held bytes beside what the live tensors explain) and the groups."""
    import time

    t0 = time.perf_counter()
    c = census()
    ms = (time.perf_counter() - t0) * 1e3
    held = held_bytes()
    reg = int(c.get("registered_bytes", 0))
    logger.info("%s pid=%d tag=%s: %d page-locked CPU tensor storage(s) hold %d MiB -- %d MiB in %d registered mapping(s) (exact size), %d MiB "
                "of torch's own allocator in %d MiB of its power-of-two blocks (%d MiB lost to the rounding); the allocator holds %s MiB in all "
                "(in use + cached) -- walked in %.0f ms (formhp-pincensus-1126)", MARK, os.getpid(), tag, c["n"], c["bytes"] // MIB, reg // MIB,
                int(c.get("registered_n", 0)), (c["bytes"] - reg) // MIB, (c["bucket_bytes"] - reg) // MIB,
                (c["bucket_bytes"] - c["bytes"]) // MIB, "?" if held < 0 else str(held // MIB), ms)
    for i, ln in enumerate(lines(c)):
        logger.info("%s pid=%d tag=%s #%d: %s", MARK, os.getpid(), tag, i + 1, ln)
    return c


_LAST: Dict[str, Optional[str]] = {"tag": None}


def on_switches(changed: Dict[str, Optional[str]]) -> bool:
    """formhp_pf2b_switches' poll thread: the census switch got a NEW value -> one census of this process. -> True when one ran. Never raises."""
    try:
        v = changed.get(SWITCH_ENV)
        if not v or str(v).strip() in ("", "0") or v == _LAST["tag"]:
            return False
        _LAST["tag"] = v
        log_census(str(v)[:24])
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument never ends the poll thread
        logger.warning("%s not taken (%s: %s)", MARK, type(exc).__name__, str(exc)[:120])
        return False
