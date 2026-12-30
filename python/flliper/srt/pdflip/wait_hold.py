"""WAIT-HOLD (formhp-cacheback2-1111): the matched host chain of a WAITING request is host-LOCKED until the request is seated, aborted or gone.

METAL (hf6a, boot ..._a83b354726_1111_190103.D.log): 15 of the 22 requests that recomputed 90-155k tokens had matched 89k-173k tokens at some pass
of their 110-220 s wait (``MATCH-CENSUS-DEEP accepted=104832 / 119872 / 163072 / 173504``) and lost the chain before the admission: the match of a
waiting request holds no lock (fcfs ``calc_priority`` does not even re-match), the spill (``W3-HOST-LEAF SPILL``, 150 runs, ~4.4 M tokens in 30 min)
and the arena room take any unlocked host leaf, the L2-LOST REREAD then reads the chain back from L3 (1.3-2.2 GB, up to three times) into the same
churn. The existing holds do not cover this: the read's span pin (``_pin_prefetched_span``) is released at the admission POP although the request may
still wait, and pins nothing when the tree already holds the span (``matched=N loaded=0``); LANDED-HOLD is a soft sort order (no lock, 180 s).

THE RULE: once per scheduler pass (after the match, next to the L2-LOST scan) every waiting request, head of the queue first, whose last match has a HOST
part (``host_hit_length`` > 0, ``last_host_node`` above ``last_node``) gets its host-only chain host-locked through the tree's own span pin
(``UnifiedRadixCache._pin_prefetched_span`` under the key ``wait:<rid>``: ``inc_host_lock_ref`` on every node from the match end up to the device end,
so the anchor of the end node is locked with it). A locked host node is no spill candidate and no arena victim: the spill takes OTHER leaves, never the
chain of a waiter. Device rows are NOT locked (the admission's room must stay free to take them). The hold follows the match (a new end node = the old
span unlocked, the new one locked) and ends -- the lock FALLS -- at the first of: the seat (``release`` in the admission loop), the abort / queue exit
(the per-pass sweep drops every ``wait:`` pin whose rid is not waiting; ``release_aborted_request`` too), the tree reset (it unpins every span pin), or
``FLLIPER_PDFLIP_WAIT_HOLD_MAX_S`` (default 900; an expired request is not locked again). No lock outlives its request: nothing here can leave a lock_ref corpse.
The held tokens are capped (``FLLIPER_PDFLIP_WAIT_HOLD_MAX_TOKENS``, default 600000): requests beyond the cap, in queue order, are not locked (the head of the
queue is the next to be seated), so the locks can never take the whole L2.
Rank-local trees only (pp 1, attention-reduce world 1: Form B D); ``FLLIPER_PDFLIP_WAIT_HOLD=0``: off (default on)."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict

logger = logging.getLogger(__name__)

ENV = "FLLIPER_PDFLIP_WAIT_HOLD"
MAX_TOKENS_ENV = "FLLIPER_PDFLIP_WAIT_HOLD_MAX_TOKENS"
MAX_S_ENV = "FLLIPER_PDFLIP_WAIT_HOLD_MAX_S"
KEY = "wait:"
STATE_ATTR = "_pdflip_wait_hold"       # rid -> [t0, end_node, tokens]
EXPIRED_ATTR = "_pdflip_wait_hold_expired"
EXPIRED_MAX = 512
_n = [0]


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _num(name: str, default: float) -> float:
    try:
        raw = str(os.environ.get(name, "") or "").strip()
        return float(raw) if raw else float(default)
    except ValueError:
        return float(default)


def _state(tree) -> Dict[str, list]:
    d = getattr(tree, STATE_ATTR, None)
    if d is None:
        d = {}
        try:
            setattr(tree, STATE_ATTR, d)
        except Exception:  # noqa: BLE001
            pass
    return d


def _pins(tree) -> dict:
    return getattr(tree, "_prefetch_span_pins", None) or {}


def release(tree: Any, rid: Any) -> int:
    """Unlock the waiter's chain (the seat, the abort, a new match end). Safe to call for a rid that holds nothing."""
    key = str(rid)
    st = getattr(tree, STATE_ATTR, None)
    if st:
        st.pop(key, None)
    unpin = getattr(tree, "_unpin_prefetched_span", None)
    if not callable(unpin):
        return 0
    try:
        return int(unpin(KEY + key) or 0)
    except Exception:  # noqa: BLE001 -- a release never breaks a path
        return 0


def held_rids(tree: Any) -> list:
    return [k[len(KEY):] for k in _pins(tree) if str(k).startswith(KEY)]


def scan(sched: Any, now: float = None) -> int:
    """One pass: lock the head of the queue's host chains up to the cap, drop every hold whose request is not waiting. Returns the requests held."""
    if not enabled():
        return 0
    tree = getattr(sched, "tree_cache", None)
    if tree is None or not callable(getattr(tree, "_pin_prefetched_span", None)):
        return 0
    try:
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as _URC

        if not _URC._chainmiss_local_tree(tree):
            return 0
    except Exception:  # noqa: BLE001 - unknown form: no lock
        return 0
    t = time.monotonic() if now is None else float(now)
    queue = list(getattr(sched, "waiting_queue", None) or ())
    waiting = {str(getattr(r, "rid", "")) for r in queue}
    chunked = getattr(sched, "chunked_req", None)
    st = _state(tree)
    # the sweep: no lock outlives its request
    for rid in held_rids(tree):
        if rid not in waiting:
            release(tree, rid)
    for rid in [k for k in st if k not in waiting]:
        st.pop(rid, None)
    cap = int(_num(MAX_TOKENS_ENV, 600000))
    max_s = _num(MAX_S_ENV, 900.0)
    expired = getattr(tree, EXPIRED_ATTR, None)
    if expired is None:
        expired = {}
        try:
            setattr(tree, EXPIRED_ATTR, expired)
        except Exception:  # noqa: BLE001
            pass
    used = 0
    held_n = 0
    pins = _pins(tree)
    for req in queue:
        rid = str(getattr(req, "rid", ""))
        end = getattr(req, "last_host_node", None)
        dev = getattr(req, "last_node", None)
        tokens = int(getattr(req, "host_hit_length", 0) or 0)
        cur = st.get(rid)
        eligible = (end is not None and dev is not None and end is not dev and tokens > 0 and req is not chunked
                    and rid not in expired and used + tokens <= cap)
        if eligible and cur is not None and t - cur[0] > max_s:
            expired[rid] = t
            while len(expired) > EXPIRED_MAX:
                expired.pop(next(iter(expired)))
            logger.info("WAIT-HOLD EXPIRED rid=%s held_s=%.0f: the lock falls, the request is not locked again", rid, t - cur[0])
            eligible = False
        if not eligible:
            if cur is not None or (KEY + rid) in pins:
                release(tree, rid)
            continue
        if cur is not None and cur[1] is end and (KEY + rid) in pins:
            used += cur[2]
            held_n += 1
            continue
        try:
            n = int(tree._pin_prefetched_span(KEY + rid, end, dev) or 0)
        except Exception as exc:  # noqa: BLE001 -- a hold never breaks the pass
            logger.debug("WAIT-HOLD pin failed rid=%s: %r", rid, exc)
            n = 0
        if n <= 0:
            st.pop(rid, None)
            continue
        st[rid] = [cur[0] if cur is not None else t, end, tokens]
        used += tokens
        held_n += 1
        _n[0] += 1
        if _n[0] <= 16 or _n[0] % 64 == 0:
            logger.info("WAIT-HOLD n=%d rid=%s nodes=%d host_tokens=%d held_total=%d cap=%d (the host chain of a waiting request is host-locked until it is "
                        "seated, aborted or gone; the spill takes other leaves)", _n[0], rid, n, tokens, used, cap)
    return held_n
