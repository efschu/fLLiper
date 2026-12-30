# SPDX-License-Identifier: Apache-2.0
"""formhp-shortfirst-1102 FORMHP-SHORTFIRST (strand 6 (e)): requests with a SHORT uncached part are
admitted between the chunks of a long chunked prompt instead of waiting behind it.

Finding (NF 26a8d41081, boot_..._1102_145213.D.log): ``#running-req: 0, #queue-req: 12``, every pass ONE 16128-row chunk of
the 266k prompt a0d6e531 (~3900 tok/s, FORMHP-PFPY wall_ms 3808-3930), FORMHP-PFGAP ``queue_ms`` 184783-193017 for the pass's new request; the
agents' next turns (a few hundred to a few thousand new tokens on a 190k+ cached prefix) waited minutes. Cause: ``PrefillAdder.add_chunked_req``
sizes the continuation's chunk from ``rem_chunk_tokens`` -- the WHOLE chunk width -- before the waiting-queue loop runs; the loop then has no
budget and every queued request waits until the long prompt ends.

What (Form B solo host only, ``sched._formhp_solo is True``; a long SERIAL continuation in flight -- never one on the PDCONC side lane; no
forwarded schedule):
1. The pass's PLAN (once per scheduler pass, ``_pdflip_sa_pass``; made by :func:`reserved_ms` when the deadline width asks first, else by
   :func:`before_chunk`): the queue heads (at most SCAN) are matched against the radix (``match_prefix_for_req``, the call ``calc_priority``
   makes for the other cache-agnostic policies; fcfs on the Mamba radix skips it); SHORT = uncached part (total - device prefix - host hit,
   capped at the state anchor) at most ROWS x the chunk width. Shorts are picked in queue order while their PREDICTED time fits the credit.
2. ``before_chunk`` commits the plan on the final width (a pick that no longer fits the narrower width is dropped and refunded) and holds the
   picks' rows (one page of slack each) back from ``rem_chunk_tokens`` BEFORE the continuation is cut -- the adder's own grain / STATE-ALIGN
   flooring cuts the shorter chunk, nothing here touches a geometry.
3. ``after_chunk``: the held rows go back to the adder and the picks move to the queue front (stable); the waiting loop admits them with the
   same ``add_one_req`` as always -- a pick that does not fit is REFUSED there (``chunked_req_outstanding``: never a second continuation,
   never KV without its anchor) and its credit comes back at the next pass.
4. The share is the DECODE SHARE (review 51: the long prompt's price is a matter of policy, like the decode turn's): the long prompt yields
   to the short prompts what it yields to the decode -- ``formhp_pdconc.decode_share()`` (``FLLIPER_FORMHP_PDCONC_DECODE_SHARE``, Basalt
   generate.cpp:9018 ``decode_share``, default 0.5) x its own time. Measured: the interval between two continuation passes is one cycle;
   cycles without picks give ``ms_per_row`` of the long prompt (EWMA; decode rounds of running seats included -- the long pays them in any
   case); a cycle after a pass with picks gives their measured EXTRA time (cycle - long rows x ms_per_row: their rows, their L2/L3 load-back,
   an ARENA-DROP, the decode rounds they add) -> ``short_fixed_ms`` (EWMA per short beyond its rows). Credit accrues at decode_share x the
   long's own time per cycle, WITHOUT a cap (review 51: an expensive short -- a long load-back, an arena drop -- still gets through after
   enough cycles; the credit lives only as long as its long prompt), and is charged with the MEASURED extra: over a long prompt the shorts
   take at most decode_share x the long's time, the long keeps >= 1 / (1 + decode_share) of its speed (0.5 -> 67 %). No pick before
   a rate exists (the first long prompt's own first cycle, until then :func:`_start_ms_per_row`); the first short of a process is picked alone and predicted from
   its rows only, every later one from the measured ``short_fixed_ms``.
5. Interface to the deadline width (strand 5, ``formhp_pdconc.pass_deadline_rows``): a pass with picks runs ``a + b x rows + sum(fixed)``;
   :func:`reserved_ms` hands the deadline the picks' measured fixed cost of the coming pass (their rows are inside ``b x rows`` already), so
   the decode's turn is not pushed past its deadline by the picks.

6. A PASS OF THEIR OWN (qwen-ruecknahme-1223; SCHEDULER_RULES R2). In the
   long prompt's pass a short one waited for all of its rows: device 23.12., prompts of 30-45 tokens beside one of
   70 000 had their first token after 1.8-6.1 s, 1.7-2.0 s of it their own wide pass; alone they take 0.1-0.5 s. So the picks take the coming pass
   ALONE when their held rows are at most ``FLLIPER_FORMHP_SHORT_PASS_FRAC`` (0.125) of the piece the long prompt would have run; it sits this one
   pass out IN PLACE at its piece's end (extend range (n, n): the park ``add_chunked_req`` knows for a pool that cannot pay), its next piece is the
   next pass. The bounds are the ones above and one more: never two such passes in a row (a pick of the pass behind one rides, as before), at most
   the credit of point 4 over the long prompt, its price the pass's MEASURED time. No pick got in (a seat, the pool) = the long prompt takes the
   pass after all. ``FLLIPER_FORMHP_SHORT_PASS`` = 0: they ride, as before. The same in front of a long prompt's FIRST piece (FIRST-CHUNK-PACK
   below: a session's first request and the short ones it sends along are in the queue together): once per long prompt.

Bit-identity: only the order / admission of the same computations. The long prompt's chunk boundaries move (they already move with
FORMHP-CHUNKFIT's free-VRAM width); every cut is the adder's own floor.

Switches (default ON, rule 14.10.): ``FLLIPER_FORMHP_SHORT_FIRST`` (0 = the old order); named bounds ``FLLIPER_FORMHP_SHORT_FIRST_ROWS`` (0.5:
at most this share of one pass's rows) and ``FLLIPER_FORMHP_SHORT_FIRST_SCAN`` (12 queue heads). One FORMHP-SHORTFIRST line per pass that
picks (with the decode share it used), plus a summary every 64 continuation passes.

FIRST-CHUNK-PACK (formhp-firstchunk-pack-1103, :func:`first_chunk_pack`) covers the pass SHORTFIRST's credit cannot reach: the FIRST chunk of
a fresh long head. Own switch ``FLLIPER_FORMHP_FIRST_CHUNK_PACK`` (default ON), bounds shared with SHORTFIRST; the effect line reports the
picked shorts' full-prefix staging (their rows are not in the width/deadline price of this pass).

Fremdprojekte: vLLM V1 scheduler (Apache-2.0) ``long_prefill_token_threshold`` / ``max_num_partial_prefills`` -- caps the tokens a long prompt
takes per step so short prompts share the step (the idea of the held rows; vLLM caps by a fixed token count, here by measured time);
SGLang upstream (Apache-2.0) has no short-first between chunks (one chunked request owns the chunk budget); Basalt (MIT) reads one prompt
per ``Prefill::run`` and has no queue to reorder; its ``decode_share`` is the share used here. No code copied.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

from flliper.srt import projection as _projection

logger = logging.getLogger(__name__)

MARK = "FORMHP-SHORTFIRST"
EWMA = 0.3
_PDCONC = "flliper.srt.formhp_pdconc"


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_SHORT_FIRST", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _pdconc() -> Any:
    m = sys.modules.get(_PDCONC)
    if m is None:
        try:
            from flliper.srt import formhp_pdconc as m  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001
            return None
    return m


def share() -> float:
    """The decode share of the PDCONC alternation (``formhp_pdconc.decode_share``): the long prompt yields to the short prompts what it yields
    to the decode. 0 = the long prompt yields nothing (no picks)."""
    m = _pdconc()
    try:
        return max(0.0, float(m.decode_share())) if m is not None else 0.5
    except Exception:  # noqa: BLE001
        return 0.5


def rows_frac() -> float:
    return min(0.9, max(0.0, _f("FLLIPER_FORMHP_SHORT_FIRST_ROWS", 0.5)))


def scan_max() -> int:
    return max(0, int(_f("FLLIPER_FORMHP_SHORT_FIRST_SCAN", 12)))


class State:
    """Per scheduler: the measured rates, the credit, the plan of the pass in flight and what the last committed pass contained."""

    def __init__(self) -> None:
        self.long_rid: Optional[str] = None
        self.ms_per_row: Optional[float] = None      # the long prompt's cycle ms per row (cycles without picks)
        self.start_ms_per_row: Optional[float] = None    # its start value while no cycle is measured (_start_ms_per_row)
        self.short_fixed_ms: Optional[float] = None  # measured extra ms per admitted short beyond its rows
        self.credit_ms = 0.0
        self.last_t: Optional[float] = None
        self.last: Dict[str, Any] = {}
        self.plan_key: Any = None
        self.plan: Dict[str, Dict[str, float]] = {}
        self.plan_committed = True
        self.plan_why = ""
        self.passes = 0
        self.picked_total = 0
        self.admitted_total = 0
        self.refunded_total = 0
        self.skips: Dict[str, int] = {}
        self.own_last = False                        # the pass before this one was the picks' own (point 6)
        self.order_seen: Any = None                  # the queue short_before_long has looked at last
        self.own_passes = 0
        self.own_empty = 0                           # ... that no pick got into: the long prompt took them after all
        # FIRST-CHUNK-PACK (formhp-firstchunk-pack-1103, below): the fresh-head planner's once-per-pass key, the last packed head's rid, the
        # census and the FEATURE-EFFECT clocks. Namespaced fc_*: the SHORTFIRST fields above keep their meaning untouched.
        self.fc_key: Any = None
        self.fc_head: Optional[str] = None
        self.fc_packs = 0
        self.fc_picked_total = 0
        self.fc_refused_total = 0
        self.fc_held_sum = 0
        self.fc_width_sum = 0
        self.fc_staged_sum = 0
        self.fc_last_t: Optional[float] = None


def state(sched: Any) -> State:
    st = getattr(sched, "_formhp_short_first", None)
    if st is None:
        st = State()
        try:
            sched._formhp_short_first = st
        except Exception:  # noqa: BLE001
            pass
    return st


def _ewma(old: Optional[float], new: float) -> float:
    return new if old is None else (1.0 - EWMA) * old + EWMA * new


def _n(x: Any) -> int:
    """len() of an optional sequence/tensor. Never ``x or ()``: an empty torch.Tensor has no truth value (crash 230ai-2,
    RuntimeError 'Boolean value of Tensor with no values is ambiguous' on req.prefix_indices)."""
    return 0 if x is None else len(x)


def _total_len(req: Any) -> int:
    return _n(getattr(req, "origin_input_ids", None)) + _n(getattr(req, "output_ids", None))


def uncached(req: Any) -> int:
    """The tokens the prefill of ``req`` computes: total minus the matched device prefix + host hit (``num_matched_prefix_tokens``), the usable
    prefix capped at the state anchor where one is stamped (a Mamba prefix without its state at the end is recomputed)."""
    total = _total_len(req)
    cached = int(getattr(req, "num_matched_prefix_tokens", 0) or 0)
    if not cached:
        cached = _n(getattr(req, "prefix_indices", None)) + int(getattr(req, "host_hit_length", 0) or 0)
    anchor = getattr(req, "state_anchor_depth", None)
    if isinstance(anchor, int) and anchor >= 0:
        cached = min(cached, anchor)
    return max(0, total - min(cached, total))


def _match(sched: Any, req: Any) -> None:
    try:
        from flliper.srt.managers.schedule_policy import match_prefix_for_req

        match_prefix_for_req(sched.tree_cache, req)
    except Exception:  # noqa: BLE001 -- unmatched: the last match the request carries (or none) decides
        pass


def _ceil(n: int, page: int) -> int:
    page = max(1, int(page or 1))
    return -(-int(n) // page) * page


def _rows_held(u: float, page: int) -> int:
    return _ceil(int(u), page) + max(1, int(page or 1))   # one page of slack: the adder's own page / anchor rounding


def side_lane(sched: Any, creq: Any) -> bool:
    """Review 51 (4): the continuation runs (or would run) on the PDCONC side lane beside the decoding seats -- a side read is live, or
    ``side_takes_chunk`` says the coming chunk goes there. Such a continuation is never touched here (SIDE=0 today: always False)."""
    m = _pdconc()
    if m is None:
        return False
    try:
        if m.side_read_active() or m.side_chunk_in_flight():
            return True
        return bool(m.side_takes_chunk(sched, int(m.exact_rest_rows(creq))))
    except Exception:  # noqa: BLE001 -- unreadable: treated as side (nothing touched)
        return True


def _start_ms_per_row(sched: Any, creq: Any, width: int) -> Optional[float]:
    """Until the first cycle of a process's first long prompt is measured its rate is D's own measured prefill price (formhp_pdv100_adopt.d_live_price: this boot's passes, or the curve the boot before
    left), and on a server without one the line through the passes this process has run (formhp_chunk_fit.chunk_line; the warm-up leaves enough of them). None without either: the first cycle measures it.

    What the wait for that cycle cost: a cycle lies between two continuation passes, so beside the very first long prompt after a start nobody got in until two of its pieces had been read, and beside one of two pieces nobody at all."""
    w = max(1, int(width))
    m = sys.modules.get("flliper.srt.formhp_pdv100_adopt")
    try:
        got = m.d_live_price() if m is not None else None
        v = 1000.0 * float(got[0](w, _n(getattr(creq, "prefix_indices", None)))) / w if got is not None else 0.0
        if v > 0.0:
            return v
        cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
        line = cf.chunk_line() if cf is not None else None
        return None if line is None else float(line[0]) / w + float(line[1])
    except Exception:  # noqa: BLE001 -- no price: the first cycle measures it
        return None


def passes_until_ride(sched: Any, req: Any, u: int, width: int, page: int = 1) -> Optional[int]:
    """How many passes from now ``req`` (``u`` uncached tokens; queued or about to be) is IN a prefill pass beside what is ahead of it: 1 = the
    next pass. None = it does not ride and waits for everything ahead (more rows than a pass yields to short prompts, the switches off, not
    the solo host, a side read, more queued heads than are scanned). The rule is the admission's own, pass by pass: :func:`before_chunk` beside
    a long prompt in flight (at most ``rows_frac`` x ``width`` rows a pass, in queue order, within the credit) and :func:`first_chunk_pack` beside
    one that begins (no credit); only short prompts ahead: the loop packs them in order. Used by the V100 switch
    (formhp_pdv100_adopt.d_wait), pinned against the picks themselves in test_formhp_pdv100_weiche_1222."""
    if not on() or getattr(sched, "_formhp_solo", None) is not True or int(width) <= 0:
        return None
    creq = getattr(sched, "chunked_req", None)
    if creq is req:
        return None
    ahead: List[Any] = []
    for r in list(getattr(sched, "waiting_queue", ()) or ()):
        if r is req:
            break
        ahead.append(r)
    rows = [uncached(r) for r in ahead]
    if creq is not None:
        if _eligible(sched) is None or side_lane(sched, creq):
            return None
    elif not any(x >= int(width) for x in rows):
        return max(1, -(-(sum(rows) + int(u)) // int(width)))
    elif not fc_on():
        return None
    width = int(width)
    cap, sh = int(width * rows_frac()), share()
    if _rows_held(u, page) > cap or len(ahead) >= scan_max() or sh <= 0.0:
        return None
    # the picks, pass by pass, by _begin's own rule: queue order, <= cap rows a pass, the predicted time within the credit; the credit grows by
    # the share of the long prompt's rows of each pass
    st = state(sched)
    first_pass_of_long = creq is None
    rate = st.ms_per_row if st.ms_per_row is not None else (None if creq is None else _start_ms_per_row(sched, creq, width))
    fixed = (st.short_fixed_ms or 0.0) / rate if rate else 0.0             # a short's measured cost beyond its rows, in rows
    known = st.short_fixed_ms is not None
    credit = sh * width
    if creq is not None and st.long_rid == str(getattr(creq, "rid", "")) and rate:
        credit = max(0.0, st.credit_ms / rate + (sh * int(st.last.get("long_rows", 0)) if st.last else 0.0))
    todo = [float(x) for x in rows if 0 < x and _rows_held(x, page) <= cap] + [float(u)]      # a long one waits behind the long prompt
    rest = width if creq is None else max(0, _total_len(creq) - _n(getattr(creq, "prefix_indices", None)))
    own_last, begins = bool(st.own_last), False
    for n in range(1, 65):
        held, keep = 0, []
        if begins:                                                         # the long prompt begins behind the short ones' own pass: its first piece takes the whole width
            begins, credit = False, sh * width
            continue
        if not (rate is None and not first_pass_of_long and n == 1):       # no rate yet: the coming pass measures it, nobody is picked
            for k, x in enumerate(todo):
                r_, pred = _rows_held(x, page), x + fixed
                if held + r_ > cap or (not first_pass_of_long and (pred > credit or (not known and held > 0))):
                    if k == len(todo) - 1:
                        break
                    keep.append(x)
                    continue
                if k == len(todo) - 1:
                    return n
                held += r_
                if not first_pass_of_long:
                    credit -= pred
            known = known or held > 0
        todo = (keep if held else todo[:-1]) + [float(u)]
        own_last = own_pass_on() and not own_last and 0 < held <= own_pass_frac() * min(width - held, rest)      # point 6: a pass of the picks alone gives no credit, the long prompt ran nothing
        if own_last:
            begins = first_pass_of_long
        else:
            credit = (sh * width) if first_pass_of_long else credit + sh * (width - held)
            rest = max(0, rest - (width - held))
        first_pass_of_long = False
    return None


def _eligible(sched: Any) -> Optional[Any]:
    if not on() or getattr(sched, "_formhp_solo", None) is not True:
        return None
    from flliper.srt import formhp_places

    if formhp_places.one_prompt(sched):   # FORMHP-PLACES: this model reads a prompt to its end before the next one begins; the short ones come behind it (short_before_long)
        return None
    try:   # formhp-pf2b-othershold-1127 (291): while a PF2b attempt stands for the carried request no rows are held back for a short prompt --
        # it waits for the episode's end (formhp_pf2b_exec.others_hold: the admission loop defers it), a second request ends a READY episode
        import sys as _sys

        _x = _sys.modules.get("flliper.srt.formhp_pf2b_exec")
        if _x is not None and _x.others_hold(sched) is not None:
            return None
    except Exception:  # noqa: BLE001 -- unknown: as before
        pass
    return getattr(sched, "chunked_req", None)


def _account(st: State, waiting_rids: set, now: float) -> None:
    """The cycle that just ended (previous committed continuation pass -> now): which picks were admitted, what the cycle cost, the rates and
    the credit (no cap)."""
    last = st.last
    if st.last_t is None or not last:
        return
    dt = (now - st.last_t) * 1e3
    picks: Dict[str, Dict[str, float]] = last.get("picks", {})
    admitted = [r for r in picks if r not in waiting_rids]
    _fe_account(picks, admitted, now, st, int(last.get("long_rows", 0)), dt)
    for r in picks:
        if r in waiting_rids:   # refused by the adder (room, seats, a lane, a pending prefetch): its credit comes back
            st.credit_ms += picks[r]["pred"]
            st.refunded_total += 1
    long_rows = int(last.get("long_rows", 0))
    st.admitted_total += len(admitted)
    rate = st.ms_per_row if st.ms_per_row is not None else st.start_ms_per_row
    if not admitted:
        if long_rows > 0 and dt > 0:
            rate = st.ms_per_row = _ewma(st.ms_per_row, dt / long_rows)
    elif rate is not None:
        extra = max(0.0, dt - long_rows * rate)
        rows = sum(picks[r]["rows"] for r in admitted)
        pred = sum(picks[r]["pred"] for r in admitted)
        st.credit_ms += pred - extra   # charged with the MEASURED extra, not the prediction
        st.short_fixed_ms = _ewma(st.short_fixed_ms, max(0.0, extra - rows * rate) / len(admitted))
    if rate is not None and long_rows > 0:
        st.credit_ms += share() * long_rows * rate   # review 51 (2): no cap


# ---- formhp-feffect-1102 FEATURE-EFFECT name=short-first --------------------------------------------------------------------------------
#: hypothesis: a short prompt queued behind a long chunked one is admitted within FE_TARGET_S (boot 145213 16:08: queue_ms 185-193 s); physics =
#: DERIVED per window (review 65): the earliest a pick can enter is the next pass, so the bound is one cycle of the long prompt -- the window's
#: measured cycle p50 (the interval between two continuation passes); no cycle measured = unknown; the price is the long prompt's speed -- it
#: keeps >= 1 / (1 + decode_share) by construction, less = HARM
FE_NAME = "short-first"
FE_TARGET_S, FE_PHYSICS_S = 10.0, None


def _fe_physics(f, win_s):
    from flliper.srt import feature_effect as fe

    cyc = f.samples.get("cycle_s", [])
    return (fe.pct(cyc, 0.5) if cyc else None), "one_long_prompt_cycle_p50_measured_this_window"


def _fe_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    long_ms, extra_ms = float(f.counters.get("long_ms", 0.0)), float(f.counters.get("extra_ms", 0.0))
    keep = long_ms / (long_ms + extra_ms) if long_ms + extra_ms > 0 else 1.0
    bound = 1.0 / (1.0 + share())
    extra = (f"admitted={int(f.seen.get('metric', 0))} refused={int(f.counters.get('refused', 0))} long_keep={keep:.2f} "
             f"long_keep_bound={bound:.2f} decode_share={share():.2f}")
    if keep < bound - 0.05:
        return "HARM", f"the long prompt kept {keep:.0%} of its speed, below 1/(1+decode_share) = {bound:.0%}", extra
    if not f.samples.get("metric"):
        return "NO_EFFECT", "no short prompt admitted between the chunks in this window", extra
    v, why = fe.default_verdict(f)
    return v, why, extra


def _fe_account(picks, admitted, now: float, st: "State", long_rows: int, dt_ms: float) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "queue_s_until_admitted", FE_TARGET_S, FE_PHYSICS_S, cost="long_prompt_speed_share",
                    physics_src="unknown(no_cycle_measured)", verdict_fn=_fe_verdict, physics_fn=_fe_physics)
        if dt_ms > 0 and long_rows > 0:
            fe.observe(FE_NAME, float(dt_ms) / 1e3, key="cycle_s")
        for r in admitted:
            q0 = float(picks[r].get("q0", 0.0) or 0.0)
            if q0 > 0.0 and now >= q0:
                fe.observe(FE_NAME, now - q0)
        refused = len(picks) - len(admitted)
        if refused:
            fe.count(FE_NAME, "refused", refused)
        if st.ms_per_row is not None and long_rows > 0:
            lm = long_rows * st.ms_per_row
            fe.count(FE_NAME, "long_ms", lm)
            if admitted:
                fe.count(FE_NAME, "extra_ms", max(0.0, dt_ms - lm))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _begin(sched: Any, running_batch: Any, width: int, page: int) -> Optional[State]:
    """The pass's plan, made once per scheduler pass: account the last cycle, pick the shorts against the credit. None = not eligible."""
    creq = _eligible(sched)
    if creq is None or not isinstance(width, int) or width <= 0:
        return None
    st = state(sched)
    key = getattr(sched, "_pdflip_sa_pass", None)
    if key is not None and key == st.plan_key:
        return st
    if not st.plan_committed:   # a plan made for a pass that never reached its chunk: its credit comes back
        for v in st.plan.values():
            st.credit_ms += v["pred"]
    st.plan_key, st.plan, st.plan_committed, st.plan_why = key, {}, False, ""
    if side_lane(sched, creq):
        st.plan_why = "side_lane"
        st.skips["side_lane"] = st.skips.get("side_lane", 0) + 1
        st.last, st.last_t = {}, None   # the side phase is no cycle of this accounting
        return st
    now = time.perf_counter()
    waiting = list(getattr(sched, "waiting_queue", ()) or ())
    rids = {str(getattr(r, "rid", "")) for r in waiting}
    new_long = st.long_rid != str(creq.rid)
    if not new_long:
        _account(st, rids, now)
    rate = st.ms_per_row if st.ms_per_row is not None else (_start_ms_per_row(sched, creq, width) if waiting else None)
    st.start_ms_per_row = None if st.ms_per_row is not None else rate
    if new_long:   # a new long prompt: a fresh credit from the rate measured so far (if any)
        st.long_rid, st.last, st.own_last = str(creq.rid), {}, False
        st.credit_ms = share() * width * rate if rate is not None else 0.0
    st.last_t = now
    st.passes += 1
    cap = int(width * rows_frac())
    seats = None
    try:   # the continuation sits on one of them and holds its request slot (``slot_held``): what is left is the picks'
        seats = int(sched.get_num_allocatable_reqs(len(getattr(running_batch, "reqs", ()) or ()), 1)) - 1
    except Exception:  # noqa: BLE001
        seats = None
    if cap <= 0 or (seats is not None and seats <= 0) or share() <= 0.0:
        return st
    held = 0
    first = None
    for req in waiting[: scan_max()]:
        if req is creq or str(getattr(req, "rid", "")) == st.long_rid:
            continue
        if seats is not None and len(st.plan) >= seats:
            break
        if rate is None:
            break   # the long prompt's rate is measured first (one cycle without picks)
        if st.short_fixed_ms is None and st.plan:
            break   # the first short of a process is predicted from its rows only: one, measured, before any second
        if _projection.other_strength(first, req):
            continue   # FORMHP-PROJECTION: the picks of a pass have one strength
        _match(sched, req)
        u = uncached(req)
        if u <= 0:
            continue
        rows = _rows_held(u, page)
        if held + rows > cap:
            continue
        fixed = st.short_fixed_ms or 0.0
        pred = fixed + u * rate
        if pred > st.credit_ms:
            continue
        ts = getattr(req, "time_stats", None)
        q0 = float(getattr(ts, "wait_queue_entry_time", 0.0) or 0.0) if ts is not None else 0.0
        st.plan[str(req.rid)] = {"rows": float(u), "pred": pred, "fixed": fixed, "q0": q0}
        first = req if first is None else first
        held += rows
        st.credit_ms -= pred
    return st


def reserved_ms(sched: Any, width: int, page: int = 1) -> float:
    """For the deadline width (strand 5, ``formhp_pdconc.pass_deadline_rows``): the measured fixed cost the coming pass's picks add to its wall
    (``sum(short_fixed_ms)``; their rows are inside ``b x rows`` already). 0.0 = no picks / not eligible / unmeasured. Makes the pass's plan if
    none exists yet (once per pass); never raises."""
    try:
        if getattr(sched, "_pdflip_sa_pass", None) is None:
            return 0.0   # no pass key: the plan is made once, by before_chunk (no second accounting of the same cycle)
        st = _begin(sched, getattr(sched, "running_batch", None), int(width), int(page))
        return float(sum(v["fixed"] for v in st.plan.values())) if st is not None else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def fitting_reserved_ms(sched: Any, width: int, page: int = 1) -> Optional[float]:
    """formhp-pdcurve-1103 (reserve fit): the fixed cost of the planned picks that RIDE a pass of ``width`` rows -- the same fit
    :func:`before_chunk` applies on the final width (plan order, ``int(width x rows_frac)`` rows, one page of slack each). The plan is made on
    the width HINT; a deadline width narrowed by the reservation itself refunds every pick that no longer fits (230au:
    refunded 13 -> 211 while picked stayed 14 -> 23; 'chunk <= 128 rows ... reserved 597 ms by short_first' -- a 204-row pick in
    a 64-row share). Reads the existing plan only (no plan is made here).

    Package 2 (review G4, ``None`` instead of ``0``): ``0.0`` means "a plan exists and NO pick rides this width" (the reservation really is
    void); ``None`` means "cannot tell" (no plan / side lane / unreadable) -- the caller keeps the planned reservation then, never turns an
    unknown into a free width. Never raises."""
    try:
        st = state(sched)
        if st.plan_why == "side_lane" or not st.plan:
            return None
        cap = int(int(width) * rows_frac())
        held, fixed = 0, 0.0
        for v in st.plan.values():
            rows = _rows_held(v["rows"], int(page))
            if held + rows <= cap:
                held += rows
                fixed += float(v["fixed"])
        return fixed
    except Exception:  # noqa: BLE001
        return None


def before_chunk(sched: Any, adder: Any, running_batch: Any = None) -> Optional[Dict[str, Any]]:
    """Before ``adder.add_chunked_req``: commit the pass's plan on the final width and hold the picks' rows back. None = nothing to do (off,
    not the Form B solo host, no continuation, a forwarded schedule, the side lane, no budget)."""
    creq = _eligible(sched)
    width = getattr(adder, "rem_chunk_tokens", None)
    if creq is None or not isinstance(width, int) or width <= 0:
        return None
    try:
        if adder.scheduled_extent_for(creq) is not None:
            return None
    except Exception:  # noqa: BLE001
        pass
    page = int(getattr(adder, "page_size", 1) or 1)
    st = _begin(sched, running_batch, width, page)
    if st is None:
        return None
    st.plan_committed = True
    if st.plan_why == "side_lane":
        return None
    cap = int(width * rows_frac())
    picks: Dict[str, Dict[str, float]] = {}
    held = 0
    for rid, v in st.plan.items():   # the plan was made on the width hint; the final width may be narrower (the deadline)
        rows = _rows_held(v["rows"], page)
        if held + rows <= cap:
            picks[rid] = v
            held += rows
        else:
            st.credit_ms += v["pred"]
            st.refunded_total += 1
    other = bool(picks) and _projection.other_strength(creq, next((r for r in getattr(sched, "waiting_queue", ()) if str(getattr(r, "rid", "")) in picks), creq))
    own = bool(picks) and _own_pass(st, creq, width, held, other)
    if other and not own:   # FORMHP-PROJECTION: another strength than the long prompt's cannot ride in its pass; the next own pass takes them
        for v in picks.values():
            st.credit_ms += v["pred"]
            st.refunded_total += 1
        picks, held = {}, 0
    st.last = {"picks": picks, "long_rows": 0}
    st.own_last = own
    if picks:
        adder.rem_chunk_tokens = 0 if own else width - held
        st.picked_total += len(picks)
    return {"held": held, "picks": picks, "creq": creq, "width": width, "own": own}


def own_pass_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_SHORT_PASS", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def own_pass_frac() -> float:
    return min(0.5, max(0.0, _f("FLLIPER_FORMHP_SHORT_PASS_FRAC", 0.125)))


def _own_pass(st: State, creq: Any, width: int, held: int, other: bool = False) -> bool:
    """Do the picks take the coming pass alone (point 6)? ``held`` = their rows with the slack the adder may round into."""
    if st.own_last or not own_pass_on():
        return False
    hooks = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
    if hooks is not None and hooks.HAUS_CHAIN["park"]:
        return False   # the long prompt is parked in this pass anyway and the adder admits nobody
    if other:
        return True   # another strength: an own pass is the only one they can have (their rows stay inside ``rows_frac`` of the width)
    rest = _total_len(creq) - _n(getattr(creq, "prefix_indices", None))
    return held <= own_pass_frac() * min(int(width) - held, rest)


def alone(token: Optional[Dict[str, Any]]) -> bool:
    """Is the pass that :func:`before_chunk` planned the picks' own, without a piece of the long prompt?"""
    return bool(token) and token.get("own") is True


def sit_out(token: Dict[str, Any]) -> None:
    """The long prompt's place in the picks' own pass: none. It stays the chunked request; an empty range at its piece's end is what the scheduler reads as "nothing new to cache" at the
    next step (``Scheduler.get_next_batch_to_run``: the stash asks ``extend_range.end > len(prefix_indices)``) -- a range that names rows nobody computed would put them into the cache."""
    creq = token["creq"]
    n = _n(getattr(creq, "prefix_indices", None))
    creq.set_extend_range(n, n)


def _rows_of(req: Any) -> int:
    """The rows of the piece the adder has just cut for it (``Req.extend_range``)."""
    ran = req.extend_range
    return 0 if ran is None else int(ran.length)


def long_after_all(sched: Any, adder: Any, token: Dict[str, Any], add: Any) -> Any:
    """No pick got into its own pass: the long prompt takes it. ``add(creq)`` = the adder's own cut of its piece. -> what is the chunked request now"""
    st = state(sched)
    token["own"] = st.own_last = False
    st.own_empty += 1
    adder.rem_chunk_tokens = int(token["width"])
    left = add(token["creq"])
    st.last["long_rows"] = _rows_of(token["creq"]) or int(token["width"])
    return left


def result_now(batch: Any, batch_result: Any) -> bool:
    """The picks' first tokens go out when their own pass is through, not behind the planning of the long prompt's next piece (device 23.12.: 60-400 ms)."""
    if batch is None or batch_result is None or getattr(batch, "formhp_short_pass", False) is not True:
        return False
    return getattr(batch_result, "delay_sample_func", None) is None


def after_chunk(sched: Any, adder: Any, token: Optional[Dict[str, Any]]) -> None:
    """After ``adder.add_chunked_req``: the long prompt's rows of this pass are noted, the held rows go back to the adder and the picks lead the
    queue (stable) for the waiting loop."""
    if not token:
        return
    st = state(sched)
    creq = token["creq"]
    long_rows = 0 if alone(token) else _rows_of(creq) or max(0, int(token["width"]) - int(token["held"]))
    st.last["long_rows"] = long_rows
    st.own_passes += int(alone(token))
    if st.passes % 64 == 0:
        logger.info("%s summary passes=%d picked=%d admitted=%d refunded=%d own_passes=%d (nobody got in: %d) skips=%s decode_share=%.2f", MARK, st.passes, st.picked_total,
                    st.admitted_total, st.refunded_total, st.own_passes, st.own_empty, dict(st.skips) or "{}", share())
    if not token["held"]:
        return
    adder.rem_chunk_tokens = int(getattr(adder, "rem_chunk_tokens", 0) or 0) + int(token["held"])
    picks = token["picks"]
    q = list(getattr(sched, "waiting_queue", ()) or ())
    front = [r for r in q if str(getattr(r, "rid", "")) in picks]
    rest = [r for r in q if str(getattr(r, "rid", "")) not in picks]
    try:
        sched.waiting_queue[:] = front + rest
    except TypeError:
        sched.waiting_queue = front + rest
    logger.info("%s long=%s width=%d long_rows=%d held=%d pass=%s picked=%d [%s] credit_ms=%.0f ms_per_row=%s short_fixed_ms=%s reserved_ms=%.0f "
                "share=decode_share %.2f (FLLIPER_FORMHP_PDCONC_DECODE_SHARE: the long prompt yields to short prompts what it yields to the decode)",
                MARK, str(st.long_rid)[:8], int(token["width"]), long_rows, int(token["held"]), "own" if alone(token) else "shared", len(picks),
                ", ".join(f"{r[:8]}:{int(v['rows'])}/{v['pred']:.0f}ms" for r, v in picks.items()), st.credit_ms,
                (f"{st.ms_per_row:.4f}" if st.ms_per_row is not None else "-" if st.start_ms_per_row is None
                 else f"{st.start_ms_per_row:.4f}(start:D's_measured_price)"), "-" if st.short_fixed_ms is None else f"{st.short_fixed_ms:.0f}",
                sum(v["fixed"] for v in picks.values()), share())


# ---- formhp-firstchunk-pack-1103 FIRST-CHUNK-PACK -------------------------------------------------------------------------------------
#: hypothesis (boot formb230aq, boot_weg2_dkrnfnvfp4bbar1sw311030244_66060f0908_1103_024438.D.log): a FRESH LONG head (uncached 113623 /
#: 543101; FORMHP-KV-HEADS lines 2502/3332/3982/4640 "the pass budget 16384 is spent by ...") fills the whole pass width with its FIRST chunk;
#: every SHORT queued behind it is refused at gate=trunc_len_zero rem_chunk=0 (line ~29863, uncached=171) and waits a whole pass -- measured
#: waited_s 0.1-8.9 (sum 34.5 over the ten heads that waited, D-ADMIT-AFTER-REFUSALS). Physics: hoisting the shorts ahead of that first chunk
#: (stable, inside the staging forecast window, bounded rows) lets the SAME pass admit them; the long head keeps >= half the width and is never
#: delayed by a pick. Price, named: a picked short stages its WHOLE prefix (~0.3 s at 525k cached rows) that the width/deadline price of this
#: pass did not carry -- the census counts those rows. Target: every pick reaches the seat within one pass of its plan (passes_until_seat).
FC_MARK = "FIRST-CHUNK-PACK"
FC_SWITCH = "FLLIPER_FORMHP_FIRST_CHUNK_PACK"
FC_FE_NAME = "first-chunk-pack"
FC_TARGET_PASSES = 1.0


def fc_on() -> bool:
    return str(os.environ.get(FC_SWITCH, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _fc_maxnew(req: Any) -> int:
    """The decode-side charge a fully admitted short adds to ``rem_total_tokens`` (same clip as the adder's whole-fit branch)."""
    v = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None)
    if isinstance(v, int) and v > 0:
        return v
    try:
        from flliper.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS

        return int(CLIP_MAX_NEW_TOKENS)
    except Exception:  # noqa: BLE001
        return 4096


def _fc_fe_register() -> None:
    from flliper.srt import feature_effect as fe

    fe.register(FC_FE_NAME, "passes_until_seat", FC_TARGET_PASSES, None, cost="full_prefix_staging_of_picked_shorts",
                physics_src="one_pass_cycle_p50_measured_between_qualified_passes", verdict_fn=_fc_verdict, physics_fn=_fe_physics)


def _fc_verdict(f: Any, win_s: float):
    from flliper.srt import feature_effect as fe

    staged = float(f.counters.get("staged_rows", 0.0))
    admitted = int(f.seen.get("metric", 0))
    extra = (f"packs={int(f.counters.get('packs', 0))} admitted={admitted} refused={int(f.counters.get('refused', 0))} "
             f"staged_rows={staged:.0f} (picked shorts stage their whole prefix this pass)")
    if not f.samples.get("metric"):
        return "NO_EFFECT", "no short head shared a fresh long head's first pass in this window", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def first_chunk_pack(sched: Any, adder: Any, running_batch: Any = None) -> Optional[Dict[str, Any]]:
    """FIRST-CHUNK-PACK plan: hoist the SHORT queued heads ahead of a FRESH LONG head's first chunk so ONE pass carries all of them. Called once
    per scheduler pass right before ``waiting_queue``'s admission loop; the account side is :func:`first_chunk_pack_account`. No-ops when off, off
    the Form B solo host (same eligibility as SHORTFIRST), while a continuation is in flight (SHORTFIRST's own case), without a chunk width, for
    fewer than two queued heads, for a head that does NOT fill the width, or once per long-head rid. Picks are the heads behind the long one INSIDE
    the staging forecast window (``q[:room_seats]``, the window chunk_fit_width/set_pass_requests priced -- what is hoisted was staged anyway),
    capped by rows_frac()/scan_max() and the loop's own seat basis (``_uniform_allocatable_reqs`` minus one seat reserved for the long head,
    ``prefill_max_requests`` counted over the whole ``can_run_list`` incl. carried tails). Coverage gate: ``rem_total_tokens`` must fund the full
    width PLUS the picked shorts' decode-side charge, else the trailing picks drop. Reorder inside the window only; geometry stays the adder's."""
    try:
        return _fc_plan(sched, adder, running_batch)
    except Exception:  # noqa: BLE001 -- planning must never break the admission pass
        logger.debug("%s plan skipped", FC_MARK, exc_info=True)
        return None


def short_before_long(sched: Any) -> int:
    """FIRST-CHUNK-PACK for a model that reads one prompt at a time (``formhp_places.one_prompt``): no pass has room for a second request, so the short ones that wait behind a long one that has not begun go in front of it in
    the queue, and are read one behind the other. The bounds are the pack's own: short ones of at most ``rows_frac`` of a pass's rows together, among the first ``scan_max`` that wait, and ONCE per long prompt
    (``fc_head``): who comes later stays behind it, so a stream of short requests never holds it up for good. While a conversation waits that has been paused (``req._places_paused``) nobody goes in front of anybody: it is the next one.
    Asked in front of the question for a place (``formhp_places.waits``): that is the first one's. -> how many went in front"""
    from flliper.srt import formhp_places

    if not fc_on() or getattr(sched, "_formhp_solo", None) is not True or getattr(sched, "chunked_req", None) is not None or not formhp_places.one_prompt(sched):
        return 0
    q, width = list(getattr(sched, "waiting_queue", ()) or ()), int(getattr(sched, "chunked_prefill_size", 0) or 0)
    if len(q) < 2 or width <= 0 or _total_len(q[0]) < width or any(getattr(r, "_places_paused", False) is True for r in q):
        return 0
    st, head = state(sched), q[0]
    rid, seen = str(getattr(head, "rid", "?")), tuple(id(r) for r in q[: scan_max()])
    if st.fc_head == rid or st.order_seen == seen:
        return 0
    st.order_seen = seen                                 # (the same queue is asked about once: a match walks the whole prompt)
    _match(sched, head)
    if uncached(head) < width:
        return 0
    page, cap, held, front = int(getattr(sched, "page_size", 1) or 1), int(width * rows_frac()), 0, []
    for r in q[1: scan_max()]:
        _match(sched, r)
        rows = _rows_held(uncached(r), page)
        if held + rows <= cap:
            front.append(r)
            held += rows
    if not front:
        return 0
    sched.waiting_queue[:] = front + [r for r in q if not any(r is x for x in front)]
    st.fc_head = rid
    st.fc_packs += 1
    st.fc_picked_total += len(front)
    logger.info("%s head=%s uncached=%d: %d short request(s) of %d rows together are read before it, one behind the other (once per long prompt; this model reads one prompt at a time)", FC_MARK, rid[:8], uncached(head), len(front), held)
    return len(front)


def _fc_plan(sched: Any, adder: Any, running_batch: Any) -> Optional[Dict[str, Any]]:
    if not fc_on():
        return None
    if getattr(sched, "_formhp_solo", None) is not True:
        return None
    if getattr(sched, "chunked_req", None) is not None:
        return None   # SHORTFIRST's own case already holds rows back there (before_chunk)
    width = getattr(adder, "rem_chunk_tokens", None)
    if not isinstance(width, int) or width <= 0:
        return None   # chunked prefill off -> the head cannot fill the width by truncation
    q = list(getattr(sched, "waiting_queue", ()) or ())
    if len(q) < 2:
        return None
    st = state(sched)
    key = getattr(sched, "_pdflip_sa_pass", None)
    head = q[0]
    head_rid = str(getattr(head, "rid", "?"))
    if st.fc_head is not None and st.fc_head == head_rid:
        return None   # at most ONE hoist per long-head rid: the head may not age behind repeated re-plans
    _match_needed = None  # noqa: F841 -- F4: no match here; uncached() reads what THIS pass already matched
    u_head = uncached(head)
    if u_head < width:
        return None   # the head does not fill the pass (covers a fully cached head) -- the loop shares the rest by itself
    cap = int(width * rows_frac())
    if cap <= 0:
        return None
    # F1: stay inside the staging forecast window the width decision priced (room_seats heads incl. the head itself).
    try:
        from flliper.srt import formhp_scheduler_hooks as _hooks

        room = int(_hooks.room_seats(sched))
    except Exception:  # noqa: BLE001 -- unreadable: fall back to the scan bound
        room = scan_max()
    hi = max(1, min(room if room > 0 else scan_max(), scan_max(), len(q)))
    # F6: the loop's OWN seat basis, not a second opinion. The count arm stops at len(can_run_list) >= _uniform_allocatable_reqs(...) + carried;
    # prefill_max_requests counts the whole list. Keep one seat and one count slot for the long head this pass.
    carried = len(getattr(adder, "can_run_list", ()) or ()) if getattr(adder, "multi_anchor_tails", False) else 0
    limit: Optional[int] = None
    try:
        bs = len(getattr(running_batch, "reqs", ()) or ())
        slot_held = sched._carried_slot_held(getattr(adder, "can_run_list", []), getattr(adder, "multi_anchor_tails", False))
        avail = int(sched._uniform_allocatable_reqs(bs, getattr(sched, "_pp_head_inputs_this_pass", None), slot_held))
        limit = max(0, avail - 1)                      # minus one seat: the long head's seat stays THIS pass
    except Exception:  # noqa: BLE001
        limit = None
    max_n = getattr(adder, "prefill_max_requests", None)
    if isinstance(max_n, int) and max_n > 0:
        room_n = max(0, max_n - carried - 1)           # whole-list count gate incl. carried tails, one slot for the long head
        limit = room_n if limit is None else min(limit, room_n)
    if limit is not None and limit <= 0:
        return None
    picks: List[Any] = []
    held = 0
    charges = 0
    page = int(getattr(adder, "page_size", 1) or 1)
    rem_total = getattr(adder, "rem_total_tokens", None)
    rem_total = float(rem_total) if isinstance(rem_total, (int, float)) else None
    for idx in range(1, hi):
        req = q[idx]
        if limit is not None and len(picks) >= limit:
            break
        if picks and _projection.other_strength(picks[0][2], req):
            continue   # FORMHP-PROJECTION: the picks of a pass have one strength
        u = uncached(req)
        if u <= 0:
            continue
        rows = _rows_held(u, page)
        if held + rows > cap:
            continue   # like _begin: the next queued head may still fit what is left of the cap
        picks.append((str(getattr(req, "rid", "")), idx, req, _ceil(u, page)))
        held += rows
        charges += _fc_maxnew(req)
        # F2 coverage: the SAME pass must still fund the long head's remaining chunk -- rem_total_tokens covers the full width
        # (the hoisted rows return to it through the loop's own budget arithmetic) plus every picked short's decode-side charge.
        while picks and rem_total is not None and width + charges > rem_total:
            _rid, _idx, _req, _rows = picks.pop()
            held -= _rows_held(uncached(_req), page)
            charges -= _fc_maxnew(_req)
    if rem_total is not None and width + charges > rem_total:
        return None   # even the bare long chunk does not fit the lifetime budget -- nothing to plan around
    if not picks:
        return None
    other = _projection.other_strength(head, picks[0][2])
    if other and not own_pass_on():
        return None   # FORMHP-PROJECTION: they cannot share the head's first piece, and there is no pass of their own
    front_set = {p[0] for p in picks}
    front = [q[i] for i in range(1, hi) if str(getattr(q[i], "rid", "")) in front_set]
    window_rest = [q[i] for i in range(1, hi) if str(getattr(q[i], "rid", "")) not in front_set]
    tail = q[hi:]
    try:
        sched.waiting_queue[:] = front + [head] + window_rest + tail
    except TypeError:
        sched.waiting_queue = front + [head] + window_rest + tail  # Q-b: same order as the in-place branch
    st.fc_head = head_rid
    st.fc_key = key
    st.fc_packs += 1
    st.fc_picked_total += len(picks)
    st.fc_held_sum += held
    st.fc_width_sum += width
    staged = sum(_total_len(p[2]) for p in picks)
    st.fc_staged_sum += staged
    parts = ", ".join(f"{a[:8]}:{d}" for a, _b, _c, d in picks)
    own = own_pass_on() and (other or held <= own_pass_frac() * min(width - held, u_head))
    if own:   # SCHEDULER_RULES R2, point 6 of the module text: short beside the first piece as well -- this pass is theirs, the long prompt begins with the next one (once: ``fc_head``)
        adder.rem_chunk_tokens = held
        adder.chunked_req_outstanding = True   # nobody BEGINS in it: a long prompt, this one or another behind it, would take the rows the short ones leave as its first piece
        st.own_passes += 1
    logger.info("%s head=%s uncached=%d width=%d held=%d cap=%d window=%d pass=%s picked=%d [%s] staged_rows=%d long_first_chunk_min=%d "
                "(rows of ONE first chunk, never more than a narrow pass; picked shorts stage %d rows of prefix this pass)",
                FC_MARK, head_rid[:8], u_head, width, held, cap, hi, "own" if own else "shared", len(picks), parts, staged, 0 if own else width - held, staged)
    try:
        _fc_fe_register()
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return {"head": head_rid, "width": width, "held": held, "own": own, "picked": [(p0[0], p0[1], p0[3]) for p0 in picks],
            "rows": {p0[0]: _total_len(p0[2]) for p0 in picks}}


def first_chunk_pack_account(sched: Any, adder: Any, token: Optional[Dict[str, Any]]) -> None:
    """SAME-pass account, right after the admission loop: the pick list vs ``adder.can_run_list``. A pick that reached the list got its seat in
    the planned pass (passes_until_seat=0) and its full-prefix staging is counted; a pick the loop refused goes back to its old place in the
    queue (its snapshot index) and is counted refused. Runs on every pass of the admission loop, so ``cycle_s`` is the loop's pass cadence. Never raises."""
    try:
        if not fc_on():
            return
        st = state(sched)
        now = time.perf_counter()
        try:
            _fc_fe_register()
            from flliper.srt import feature_effect as fe

            if st.fc_last_t is not None and now > st.fc_last_t:
                fe.observe(FC_FE_NAME, now - st.fc_last_t, key="cycle_s")   # the admission loop's pass cadence: the wait bound without packing
            st.fc_last_t = now
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if token is None:
            return
        admitted = {str(getattr(r, "rid", "")) for r in getattr(adder, "can_run_list", ()) or ()}
        q = list(getattr(sched, "waiting_queue", ()) or ())
        changed = False
        for rid, idx, _rows in token["picked"]:
            if rid in admitted:
                try:
                    from flliper.srt import feature_effect as fe

                    fe.observe(FC_FE_NAME, 0.0)
                    fe.count(FC_FE_NAME, "staged_rows", float(token.get("rows", {}).get(rid, _rows)))
                except Exception:  # noqa: BLE001
                    pass
                continue
            if any(str(getattr(r, "rid", "")) == rid for r in q):
                try:
                    from flliper.srt import feature_effect as fe

                    fe.observe(FC_FE_NAME, 1.0)  # Q-c: a refused pick waits at least one more pass (the metric is not 0 by construction)
                    fe.count(FC_FE_NAME, "refused", 1)
                except Exception:  # noqa: BLE001
                    pass
                st.fc_refused_total += 1
                # the pick did not get a seat: undo the hoist for it, put it back at its snapshot index among the still-waiting heads
                rest = [r for r in q if str(getattr(r, "rid", "")) != rid]
                if len(rest) != len(q):
                    rest.insert(min(idx, len(rest)), next(r for r in q if str(getattr(r, "rid", "")) == rid))
                    q = rest
                    changed = True
        if changed:
            try:
                sched.waiting_queue[:] = q
            except TypeError:
                sched.waiting_queue = q
        logger.debug("%s accounted head=%s picked=%d admitted=%d", FC_MARK, str(token.get("head", "?"))[:8], len(token["picked"]),
                     sum(1 for rid, _i, _r in token["picked"] if rid in admitted))
    except Exception:  # noqa: BLE001 -- the account must never break the pass
        logger.debug("%s account skipped", FC_MARK, exc_info=True)
