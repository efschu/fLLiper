"""L3KEEP CACHE-SHARE: one line per minute -- which tier the prefill batches' cached tokens came from.

Why (L3KEEP-1028): the cached share of the ``Prefill batch`` lines fell over three restarts of the same agent session
(formb137 99.2 %, formb138 95.4 %, formb139 61-77 %) and the log had no line that said WHERE the cached tokens came
from or how much a restart lost; the share had to be summed by hand over ``#cached-token``. This line is the watcher's
number.

Definition (named, so the number is never read wrongly):
  * ``new`` / ``cached`` = the sums of ``#new-token`` / ``#cached-token`` over the window's ``Prefill batch`` lines
    (the same rank and the same numbers as those lines);
  * ``l3`` / ``l2`` = tokens a STORE READ delivered to the device in the window (``PDFLIP-LOAD-DEVICE tokens=``), split
    by the read's own ``l3fill_pages / pages`` (pages filled from disk = L3, the rest were in the L2 arena);
  * ``device`` = ``cached - l2 - l3`` (floor 0): the prefix the device tree already held at admission.
  A read lands just before its prefill; a read near a window edge can count in the window before its batch. The boot
  totals (``boot_*``) carry no edge error.

L3ANCHOR-1102 -- THE >100 % FIX. ``l3_tok`` was counted when the READ landed (the whole read: every token the store
delivered to the device) while ``cached`` was counted at the request's ADMISSION (``#cached-token``): two events, two
populations. A read of a request that was then retracted, aborted, or admitted with a smaller prefix (the state-aligned
extent clamps to the deepest anchor), or whose read landed in an earlier window, put tokens into ``l3`` that never
became ``cached`` -- ``boot_l3`` over ``boot_new + boot_cached`` read > 100 %. Now both sides are the SAME event:
a landed read waits per request id, and at that request's prefill batch it is attributed to the tiers CAPPED at the
request's own cached tokens (L3 first, then L2; the rest of the cached prefix was already on the device). The share terms
can therefore never exceed ``cached``. What did not fit (``unused_tok``: landed but not part of the admitted prefix) and
reads whose request never reached a batch within ``ORPHAN_S`` (``orphan_tok``) are counted and printed, never mixed
into the shares. The old definition remains for a caller that passes no request list (``reqs=None``).

One line per window (default 60 s, ``FLLIPER_L3KEEP_CACHE_SHARE_S``; 0 = no line), printed at the first prefill
batch after the window ends -- a minute without a prefill batch has no share and prints nothing.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

LINE = "L3KEEP CACHE-SHARE"

_KEYS = ("new", "cached", "l2", "l3", "batches", "reads", "unused", "orphan")
#: a landed read whose request has no prefill batch for this long is an orphan (aborted / never admitted)
ORPHAN_S = 900.0
#: pending reads kept at most (oldest leave first, counted as orphans)
PENDING_MAX = 4096


def _zero() -> Dict[str, int]:
    return {k: 0 for k in _KEYS}


_STATE: Dict[str, Any] = {"win": _zero(), "boot": _zero(), "t0": None, "n": 0, "pending": {}}


def period_s() -> float:
    try:
        return max(0.0, float(os.environ.get("FLLIPER_L3KEEP_CACHE_SHARE_S", "60") or 0.0))
    except ValueError:
        return 60.0


def reset() -> None:
    """Tests only."""
    _STATE.update(win=_zero(), boot=_zero(), t0=None, n=0, pending={})


def _add(key: str, v: int) -> None:
    _STATE["win"][key] += int(v)
    _STATE["boot"][key] += int(v)


def note_store_load(operation: Any, tokens: int, rid: Any = None) -> None:
    """At ``PDFLIP-LOAD-DEVICE``: ``tokens`` landed on the device from a store read. With ``rid`` the read waits for that
    request's prefill batch (see the module docstring); without it it counts at once, as before. Never raises."""
    try:
        tokens = max(0, int(tokens))
        rs = getattr(operation, "_pdflip_rs", None) or {}
        pages = int(rs.get("pages", 0) or 0)
        l3p = int(rs.get("l3fill_pages", 0) or 0)
        frac = min(1.0, l3p / pages) if pages > 0 else 0.0
        l3 = int(round(tokens * frac))
        _add("reads", 1)
        if rid is None:
            _add("l3", l3)
            _add("l2", tokens - l3)
            return
        pend = _STATE["pending"]
        cur = pend.get(str(rid))
        if cur is None:
            pend[str(rid)] = [tokens - l3, l3, time.monotonic()]
        else:
            cur[0] += tokens - l3
            cur[1] += l3
        while len(pend) > PENDING_MAX:
            _k = next(iter(pend))
            _l2, _l3, _t = pend.pop(_k)
            _add("orphan", _l2 + _l3)
    except Exception:  # noqa: BLE001 - an instrument never breaks a read
        pass


def _attribute(reqs, now: float) -> None:
    """The batch's requests take their landed reads, capped at their own cached tokens; stale pends become orphans."""
    pend = _STATE["pending"]
    for rid, hit in reqs:
        cur = pend.pop(str(rid), None)
        if cur is None:
            continue
        hit = max(0, int(hit))
        l3a = min(cur[1], hit)
        l2a = min(cur[0], hit - l3a)
        _add("l3", l3a)
        _add("l2", l2a)
        _add("unused", (cur[0] - l2a) + (cur[1] - l3a))
    if pend:
        stale = [k for k, v in pend.items() if now - v[2] > ORPHAN_S]
        for k in stale:
            v = pend.pop(k)
            _add("orphan", v[0] + v[1])


def batch_reqs(batch: Any) -> Optional[list]:
    """``[(rid, cached tokens), ...]`` of a prefill batch from host values only (``len`` of an index tensor is its
    shape: no sync); None when unreadable (the caller then counts reads as before)."""
    try:
        out = []
        for r in list(getattr(batch, "reqs", None) or ()):
            pi = getattr(r, "prefix_indices", None)
            out.append((str(getattr(r, "rid", "")), int(len(pi)) if pi is not None else 0))
        return out
    except Exception:  # noqa: BLE001
        return None


def _pct(a: int, b: int) -> float:
    return 100.0 * a / b if b > 0 else 0.0


def _fmt(d: Dict[str, int], prefix: str) -> str:
    tot = d["new"] + d["cached"]
    dev = max(0, d["cached"] - d["l2"] - d["l3"])
    return ("%sshare=%.1f%% %sdevice=%.1f%% %sl2=%.1f%% %sl3=%.1f%% %snew=%d %scached=%d %sdevice_tok=%d "
            "%sl2_tok=%d %sl3_tok=%d %sbatches=%d %sreads=%d %sunused_tok=%d %sorphan_tok=%d") % (
        prefix, _pct(d["cached"], tot), prefix, _pct(dev, tot), prefix, _pct(d["l2"], tot), prefix,
        _pct(d["l3"], tot), prefix, d["new"], prefix, d["cached"], prefix, dev, prefix, d["l2"], prefix, d["l3"],
        prefix, d["batches"], prefix, d["reads"], prefix, d["unused"], prefix, d["orphan"])


def note_prefill_batch(new_tokens: int, cached_tokens: int, now: Optional[float] = None,
                       reqs: Optional[Any] = None) -> Optional[str]:
    """At the ``Prefill batch`` line. ``reqs`` = ``[(rid, cached tokens of that request in this batch), ...]``: the
    requests take their landed store reads (capped). Returns the emitted line (or None). Never raises."""
    try:
        p = period_s()
        now = time.monotonic() if now is None else float(now)
        if _STATE["t0"] is None:
            _STATE["t0"] = now
        _add("new", max(0, int(new_tokens or 0)))
        _add("cached", max(0, int(cached_tokens or 0)))
        _add("batches", 1)
        if reqs is not None:
            _attribute(reqs, time.monotonic())
        if p <= 0 or now - _STATE["t0"] < p:
            return None
        _STATE["n"] += 1
        line = ("%s n=%d window_s=%.0f %s | %s (of new+cached prefill tokens; device = cached - l2 - l3; "
                "l2/l3 = store reads landed on the device, split by l3fill_pages/pages, capped per request at its "
                "cached tokens; unused = landed beyond the admitted prefix, orphan = request never reached a batch)" % (
                    LINE, _STATE["n"], now - _STATE["t0"], _fmt(_STATE["win"], ""), _fmt(_STATE["boot"], "boot_")))
        _STATE["win"] = _zero()
        _STATE["t0"] = now
        logger.info("%s", line)
        return line
    except Exception:  # noqa: BLE001 - an instrument never breaks the stats line
        return None
