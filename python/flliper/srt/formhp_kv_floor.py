# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-FLOOR: the KV stage follows the RUNNING seats; the queue's part never takes the 5090's expert slots below a floor.

THE DEFECT (formb230q, boot_weg2_dkrnfnvfp4bbar1sw311012225_9ba1319010_1101_222523.D.log). Six agent sessions at ~140k
context each, bs6: ``KVPLATZ census used=775150 queued=0`` (5 requests running, 3-6 queued). The stage went 262144 ->
458752 -> 851968 (``slots_per_layer 76->56`` / ``65->32``) and later asked for 983040
(``slots_per_layer 30->2``, refused only because the 6th prompt did not fit the top stage). The two big grows were
the QUEUE's part: ``KVPLATZ verdict=grow kv 458752->851968 (running need 458752) ... running=5 ...: deferral off
(FLLIPER_FORMHP_KV_GROW_DEFER_S=0)`` -- the cost rule of formhp-kvplatz-1027 (b) was off since formhp-int2-1027 (admission by
seat and K/V, the prefill at once). Slots per layer fell to 30; prefill p50 101 tok/s over 761 chunks < 1k tokens (82 slots: 3881
tok/s, short context 4500-5000). The census itself counts only the running set and the queue head (``census``); the cached
tree pages of finished requests were never need. What held the experts down was the admission of one more long session
while five already ran.

THE RULE (01.11.): the K/V in VRAM goes by the seats that run. For the experts there is
a least number of places per layer, about 100. The rest of a session's K/V goes to the L2 and is loaded back
with its next turn. The rule
stands over the prefill at once in exactly one case: a request whose KV would take the host expert slots below the floor
while other requests run.

THE RULE. Per tick, before the stage machine steps: the queue HEAD (FCFS) is priced by its whole lifetime (new tokens after
the shared-prefix credit + max_new + page -- not by the chunk price, else a long prompt would slip in as two chunks and
grow as a "running" request afterwards). If the stage that holds ``used + price + air`` needs MORE than the mapped /
running stage AND its host slots per layer fall below the floor (``FLLIPER_FORMHP_KV_FLOOR_SLOTS``, default 100) AND at
least one request runs, the head is held: the machine is stepped on the census WITHOUT the queue (as with nothing queued;
the admission reserve is zero then, ``admission_reserve``), the head waits for a turn end (its KV then fits the mapped stage
without a grow, or the stage grows for it with the running need smaller). Never held:
* the running requests' own KV (their grow is ``used + air``, the machine's ``must``);
* a head when nothing runs (a single 1M-token request is admitted: the stage may go below the floor for the RUNNING seat);
* a head that fits the mapped stage, or whose stage keeps the slots at or above the floor;
* a head that waited ``FLLIPER_FORMHP_KV_FLOOR_WAIT_S`` (default 30 s): the floor is a plan target, never a stall (the
  1-GB corridor ethos); it is granted for good (``granted``), and the grow then follows the chunk price as before.

The resting sessions' cached pages are no need and were not before. They leave through FORMHP-KV-DOWN (L2/L3-secured only,
formhp_kv_down.py); ``resting`` in the lines below is the tree's evictable size at the hold -- the part the stage may give
back once the running set allows.

Fremdprojekte: SGLang HiCache (write-back to the host pool, evictable = resting) and vLLM's KV offloading / LMCache keep the
RESTING KV in a host tier and admit by seats; neither prices GPU memory against a second consumer (experts), so only the
tiering idea is shared -- the floor itself is ours (the experts live in the same VRAM as the KV on this card).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-KV-FLOOR"
LINE_EVERY_S = 10.0


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = os.environ.get(name, "")
        if raw == "":
            return default
        if isinstance(default, bool):
            return raw.strip().lower() not in ("0", "false", "no", "off")
        try:
            return type(default)(raw)
        except ValueError:
            return default


def on() -> bool:
    """``FLLIPER_FORMHP_KV_FLOOR`` (default ON): the queue's KV part does not take expert slots below the floor while seats run."""
    return bool(_env("FLLIPER_FORMHP_KV_FLOOR", True))


def floor_slots() -> int:
    """``FLLIPER_FORMHP_KV_FLOOR_SLOTS`` (default 100): host expert slots per layer the queue's part may not go under."""
    return max(0, int(_env("FLLIPER_FORMHP_KV_FLOOR_SLOTS", 100)))


def wait_s() -> float:
    """``FLLIPER_FORMHP_KV_FLOOR_WAIT_S`` (default 30 s): the longest a held head waits (0 = never held)."""
    return max(0.0, float(_env("FLLIPER_FORMHP_KV_FLOOR_WAIT_S", 30.0)))


def _state(ex: Any) -> Dict[str, Any]:
    st = getattr(ex, "_kvfloor", None)
    if st is None:
        # first[rid] = when the request was first held: ONE wait budget per request across every hold episode (a head that
        # alternates, or fits for a tick and is held again, does not restart it -- 230t: 0.0/30 s, :16, :28)
        st = {"first": {}, "logged_t": 0.0, "granted": set(), "unreachable": None, "held": None}
        try:
            setattr(ex, "_kvfloor", st)
        except Exception:  # noqa: BLE001 -- a slotted double: a fresh state per call (no memory, the hold is stateless)
            pass
    return st


def _k(ex: Any, tokens: int, gdn_tokens: Optional[int] = None) -> Optional[int]:
    """Host slots per layer at a stage WITHOUT the chunk room currently lent: the floor judges the KV stage, the room comes and
    goes per chunk (a lent room in the first-stage figure would read as an unreachable floor). A TRANSIENT value of this tick:
    ``HostKvElastic.k_at`` with room 0 -- a pure function of the stages, no write to ``ex.transient`` (the fill / KV-AHEAD /
    room-copy threads read it), and nothing of it is kept in this module's state (formhp-kvfloor-1101, review point)."""
    at = getattr(ex, "k_at", None)
    if at is None:  # a desk double without the explicit-room form: its own k_for
        return ex.k_for(int(tokens), gdn_tokens)
    return at(int(tokens), gdn_tokens, 0)


def effective_floor(ex: Any, ms: Any, st: Dict[str, Any]) -> Optional[int]:
    """The floor in host slots per layer, or None when it cannot be met even at the first stage (named once): a floor above
    what the smallest stage gives would hold every queued request for the bound."""
    want = floor_slots()
    if want <= 0:
        return None
    first = _k(ex, int(ms.stage_tokens[0]))
    if first is None or int(first) < want:
        if st.get("unreachable") != (want, first):
            st["unreachable"] = (want, first)
            logger.info("%s floor %d slots_per_layer is not reachable (first stage %d tokens gives %s): the floor stays off for "
                        "this boot shape", MARK, want, int(ms.stage_tokens[0]), first)
        return None
    return want


def verdict(n_running: int, k_all: Optional[int], floor: int, waited_s: float, bound_s: float,
            fits: bool) -> Tuple[bool, str]:
    """May the queue head's KV be charged now? (True = yes). Pure."""
    if fits:
        return True, "fits the mapped stage: no grow, no expert slot taken"
    if n_running <= 0:
        return True, "nothing runs: a single request may take what it needs (the stage goes below the floor for a running seat)"
    if k_all is None:
        return True, "stage unreachable for the slot arithmetic: the grow path names it"
    if k_all >= floor:
        return True, f"slots_per_layer {k_all} stay at or above the floor {floor}"
    if bound_s <= 0:
        return True, "hold off (FLLIPER_FORMHP_KV_FLOOR_WAIT_S=0)"
    if waited_s >= bound_s:
        return True, f"held {waited_s:.1f} s >= {bound_s:.0f} s: the floor is a plan target, the request waits no longer"
    return False, (f"slots_per_layer would fall to {k_all} < floor {floor} while {n_running} request(s) run: the head waits for a "
                   f"turn end ({waited_s:.1f}/{bound_s:.0f} s)")


def _head_price(sched: Any, head: Any, credit: int) -> int:
    """The head's lifetime price in distinct new tokens: prompt (+ output so far) - shared prefix credit + max_new + page."""
    from flliper.srt.pdflip.d_seat_vram import _clip_max_new, _page_size, _req_max_new

    toks = len(getattr(head, "origin_input_ids", None) or ()) + len(getattr(head, "output_ids", None) or ())
    return max(0, toks - int(credit)) + int(_req_max_new(head, _clip_max_new())) + max(1, int(_page_size(sched)))


def _resting_tokens(sched: Any) -> int:
    try:
        return int(sched.tree_cache.evictable_size())
    except Exception:  # noqa: BLE001 -- an instrument
        return -1


def _rids(reqs: Any) -> str:
    return ",".join(str(getattr(r, "rid", "?"))[:8] for r in list(reqs or ())[:8])


def is_held(ex: Any, req: Any) -> bool:
    """True while ``req`` is the queue head this module holds (a hook for an admission that prices by chunk and would
    otherwise let the held head in on its first chunks: formhp-kvfloor-1101)."""
    st = getattr(ex, "_kvfloor", None)
    return bool(st) and st.get("held") is not None and st.get("held") == str(getattr(req, "rid", id(req)))


def decide(sched: Any, ex: Any, ms: Any, cen: Any, now: Optional[float] = None) -> Any:
    """The census the stage machine steps on this tick: ``cen`` itself, or a copy without the queue (hold). Never raises."""
    try:
        return _decide(sched, ex, ms, cen, time.monotonic() if now is None else float(now))
    except Exception as exc:  # noqa: BLE001 -- an instrument/policy never takes the tick down: the unfloored census
        n = getattr(ex, "_kvfloor_err", 0)
        try:
            ex._kvfloor_err = n + 1
        except Exception:  # noqa: BLE001
            pass
        if n < 3:
            logger.error("%s failed (%s: %s): the census stands as it is", MARK, type(exc).__name__, exc)
        return cen


def _decide(sched: Any, ex: Any, ms: Any, cen: Any, now: float) -> Any:
    st = _state(ex)
    prev_held = st.get("held")
    st["held"] = None
    first: Dict[str, float] = st["first"]
    from flliper.srt.formhp_scheduler_hooks import reads_next

    waiting = reads_next(sched)
    if not on() or not waiting:
        first.clear()
        return cen
    if cen.incoming <= 0:
        return cen
    head = waiting[0]
    rid = str(getattr(head, "rid", id(head)))
    granted: set = st["granted"]
    if len(granted) > 64 or len(first) > 64:  # prune to the live requests
        live = {str(getattr(r, "rid", id(r))) for r in waiting}
        live |= {str(getattr(r, "rid", id(r))) for r in (getattr(getattr(sched, "running_batch", None), "reqs", None) or ())}
        granted &= live
        for k in [k for k in first if k not in live]:
            del first[k]
    if rid in granted:
        return cen
    floor = effective_floor(ex, ms, st)
    if floor is None:
        return cen
    credit = int(getattr(cen, "credits", {}).get(rid, 0))
    price = _head_price(sched, head, credit)
    air = int(ms.air_tokens)
    stages = list(ms.stage_tokens)
    need = int(cen.used) + price + air
    stage_all = next((int(s) for s in stages if int(s) >= need), int(stages[-1]))
    j0 = ms._smallest_holding(int(cen.used) + air)
    must = int(stages[j0]) if j0 is not None else int(stages[-1])
    base = max(int(ex.tokens), must)
    fits = stage_all <= base
    k_all = None
    if not fits:
        gw = None if ex.gdn is None else max(stage_all, int(ex.gdn.tokens))
        k_all = _k(ex, stage_all, gw)
    t0 = first.get(rid)
    waited = 0.0 if t0 is None else now - t0
    ok, why = verdict(int(cen.n_running), k_all, floor, waited, wait_s(), fits)
    if ok:
        if t0 is not None and waited >= wait_s() > 0 and not fits and k_all is not None and k_all < floor and cen.n_running > 0:
            granted.add(rid)  # the budget is spent: never held again, whatever the next ticks look like
            ex.counters["kvfloor_bound"] = ex.counters.get("kvfloor_bound", 0) + 1
        if prev_held == rid:
            ex.counters["kvfloor_waited_ms"] = ex.counters.get("kvfloor_waited_ms", 0.0) + waited * 1e3
            logger.info("%s release rid=%s after %.1f s since its first hold: %s (stage %d -> %d, slots_per_layer %s, floor %d, "
                        "running=%d rids=%s; holds=%d bound=%d)", MARK, rid[:8], waited, why, base, stage_all, k_all, floor,
                        cen.n_running, _rids(getattr(getattr(sched, "running_batch", None), "reqs", None)),
                        ex.counters.get("kvfloor_hold", 0), ex.counters.get("kvfloor_bound", 0))
        return cen
    if t0 is None:
        first[rid] = now
        ex.counters["kvfloor_hold"] = ex.counters.get("kvfloor_hold", 0) + 1  # one per REQUEST, not per episode
    if prev_held != rid or now - st["logged_t"] >= LINE_EVERY_S:
        st["logged_t"] = now
        k_run = _k(ex, base, None if ex.gdn is None else max(base, int(ex.gdn.tokens)))
        logger.info("%s hold rid=%s price=%d (prompt %d new + max_new + page) running need %d tokens -> stage %d would give "
                    "slots_per_layer %s -> %s < floor %d (plan target FLLIPER_FORMHP_KV_FLOOR_SLOTS); running=%d rids=%s "
                    "resting_cached_tokens=%d (evictable, leaves via KV-DOWN once secured in L2/L3): %s (requests held=%d)",
                    MARK, rid[:8], price, len(getattr(head, "origin_input_ids", None) or ()) - credit, int(cen.used) + air, stage_all,
                    k_run, k_all, floor, cen.n_running,
                    _rids(getattr(getattr(sched, "running_batch", None), "reqs", None)), _resting_tokens(sched), why,
                    ex.counters.get("kvfloor_hold", 0))
    ex.last_refusal = "KV-FLOOR " + why
    st["held"] = rid
    return dataclasses.replace(cen, queued=0, queued_raw=0, reserve=0)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-demandheads-1102: the census counts the queue heads the NEXT scheduler pass can start, not every free seat's head
# ---------------------------------------------------------------------------------------------------------------------
HEADS_MARK = "FORMHP-KV-HEADS"


def heads_on() -> bool:
    """``FLLIPER_FORMHP_KV_HEADS_NEXT_TICK`` (default ON, formhp-demandheads-1102)."""
    return bool(_env("FLLIPER_FORMHP_KV_HEADS_NEXT_TICK", True))


def _pass_budget(sched: Any) -> int:
    """Tokens one prefill pass takes (``chunked_prefill_size``, capped by ``max_prefill_tokens``); 0 = unknown."""
    sa = getattr(sched, "server_args", None)
    vals = []
    for name in ("chunked_prefill_size", "max_prefill_tokens"):
        try:
            v = int(getattr(sa, name, 0) or 0)
        except (TypeError, ValueError):
            v = 0
        if v > 0:
            vals.append(v)
    return min(vals) if vals else 0


def _n(x):
    """len() of an optional sequence/tensor -- crash 230ai-2 pattern; see formhp_short_first._n."""
    return 0 if x is None else len(x)

def _uncached(req: Any) -> int:
    n = len(getattr(req, "origin_input_ids", None) or ()) + len(getattr(req, "output_ids", None) or ())
    return max(0, n - _n(getattr(req, "prefix_indices", None)))


def next_tick_heads(sched: Any, ex: Any, queue: List[Any]) -> List[Any]:
    """The part of ``queue`` (the free seats' heads, FCFS) whose KV the next pass can ask for. The scheduler's adder fills ONE
    pass of ``chunked_prefill_size`` tokens in queue order and stops at the request that crosses the budget (it becomes the
    chunked request; the rest see ``D-ADMIT-REFUSED gate=trunc_len_zero rem_chunk=0``, 230t): a head behind
    a pass-filling prefill starts only when that prefill ended -- minutes for a 260k prompt. Counting it asked the stage for
    KV nobody writes yet and took the host expert slots meanwhile (230t: ``KVPLATZ verdict=grow kv 786432->917504
    slots_per_layer 113->42 ... queued=542138`` for one 367k head + a 175k second head -- the first alone fitted the mapped stage
    (294183 + 367344 + reserve + air < 786432), no grow needed: four long heads at once, running=0, 285->57 slots,
    the first chunk prefill then ran at ~1.8k tok/s). The FIRST head is always counted (it is the next to start, its prefix is
    loaded). A running chunked request uses the pass first. Unknown pass budget (0) or the switch off: the queue as it is.
    Returns a prefix of ``queue``; names the cut (once per change)."""
    try:
        if not queue or len(queue) < 2 or not heads_on():
            return queue
        budget = _pass_budget(sched)
        if budget <= 0:
            return queue
        rem = budget
        ch = getattr(sched, "chunked_req", None)
        if ch is not None:
            rem -= min(budget, _uncached(ch))
        keep = [queue[0]]
        rem -= _uncached(queue[0])
        for r in queue[1:]:
            if rem <= 0:
                break
            keep.append(r)
            rem -= _uncached(r)
        if len(keep) < len(queue):
            key = (len(keep), len(queue), str(getattr(keep[-1], "rid", ""))[:8])
            st = _state(ex) if ex is not None else {"heads_key": None}
            if st.get("heads_key") != key:
                st["heads_key"] = key
                cuts = 0
                if ex is not None:
                    cuts = ex.counters["heads_cut"] = ex.counters.get("heads_cut", 0) + 1
                logger.info("%s counted %d of %d free-seat head(s): the pass budget %d is spent by %s (uncached %s); the rest start "
                            "after it -- their KV is asked for then (cuts=%d)", HEADS_MARK, len(keep), len(queue), budget,
                            _rids(keep), ",".join(str(_uncached(r)) for r in keep), cuts)
        return keep
    except Exception as exc:  # noqa: BLE001 -- the census input never fails the tick: the queue as it is
        logger.debug("%s failed: %s", HEADS_MARK, exc)
        return queue
