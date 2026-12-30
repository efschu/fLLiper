# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DECODEOWN (S-E1, Zielbild entkopplung-zielbild-1107.md, Freigabe 07.11.): the instruments of the decode owner -- the RUN no
longer ends for the events the loop can take itself. Every step of S-E1 books its effect here (design rules 3b):

  * counters by name (``note``): stock_empty / stock_share_cut / kv_short_grant / kv_reserve_refused / kv_reserved / kv_used / kv_stock_left (B1), finish_in_run / defer_release / defer_flush (B3),
    leave / join / switch (B2, B4), and the END reasons as before (RunGap);
  * ``note_idle`` -- the card idle of every RUN switch the host caused (RUNGAP: end + proc + pass + start), the hard merge gate's number
    (host idle ms per minute) -- and ``FEATURE-EFFECT name=decodeown metric=host_idle_ms_per_min`` against the target 300 ms/min (0.3 s/min,
    Zielbild S-E1) and against the earlier value (230v7f: ~58 s of idle over 640 ends, ~4.7 s/min in 230eb);
  * one line ``FORMHP-DECODEOWN`` every ``FLLIPER_FORMHP_DECODEOWN_EVERY`` consumed rounds (64): counters since the last line, the idle per
    minute, and how many RUN ends there were for which reason.

Cost: a dict bump per event, a clock read per consumed round; the line and the FE once per 64 rounds / window. Never raises. Switch:
``FLLIPER_FORMHP_DECODEOWN`` (default ON; the instrument only -- the features carry their own switches, default ON).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-DECODEOWN"
FE_NAME = "decodeown"
TARGET_IDLE_MS_PER_MIN = 300.0
#: the value this replaces: 230eb ~4.7 s/min of RUN-switch idle; 230v7f ~58 s over 640 ends (finish 36 / length 26 / stop_id 126 / new_request 86 / grant 132 ms p50)
BASELINE_TEXT = "230eb ~4700 ms/min, 230v7f ~58 s over 640 ends"

TARGET_BP_MS_PER_MIN = 100.0   # step 1 acceptance (Zielbild 2 "Rueckdruck" ZP-20): the engine's back-pressure wait <= 0.1 s/min
_S: Dict[str, Any] = {"consume": {}, "gap_max": 0.0, "counts": {}, "ends": {}, "idle_ms": 0.0, "idle_n": 0, "t0": None, "rounds": 0, "last_rounds": 0, "last_t": None,
                      "last_counts": {}, "fe": False, "bp_ms": 0.0, "lag_ms": 0.0, "probe_n": 0, "bp_by_bs": {}, "ring": 0, "lag": 0, "slack_warn_t": 0.0, "slack_viol": 0, "compose_us": [], "switch_lag": []}


#: review M2 (review 07.11.): requests are waiting for admission at the offer (set by the scheduler's try_start, read by DfRun._lengths): the grant stays at STOCK_FLOOR
_DEMAND: Dict[str, bool] = {"waiting": False}


def set_demand(waiting: bool) -> None:
    _DEMAND["waiting"] = bool(waiting)


def demand_waiting() -> bool:
    return bool(_DEMAND["waiting"])


def reset_for_tests() -> None:
    _DEMAND["waiting"] = False
    IN_RUN.update(depth=0, ms=0.0, n=0, walks=0, walk_ms=0.0, spill_deferred=0, prime_deferred=0, flush=0)
    FLUSH.update(n=0, rel=0, us_sum=0.0, us_max=0.0, us_last=0.0, walks=0, served=0, spills=0, capped=0, posts=0)
    RUN_LIVE["st"] = None
    _S.update(consume={}, gap_max=0.0, counts={}, ends={}, idle_ms=0.0, idle_n=0, t0=None, rounds=0, last_rounds=0, last_t=None, last_counts={}, fe=False,
              bp_ms=0.0, lag_ms=0.0, probe_n=0, bp_by_bs={}, ring=0, lag=0, slack_warn_t=0.0, slack_viol=0, compose_us=[], switch_lag=[])


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_DECODEOWN", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def every() -> int:
    try:
        return max(1, int(float(os.environ.get("FLLIPER_FORMHP_DECODEOWN_EVERY", "64") or 64)))
    except ValueError:
        return 64


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    ms = float(c.get("idle_ms", 0.0))
    per_min = ms / max(1e-9, win_s) * 60.0
    n = int(c.get("idle_n", 0))
    ends = ",".join(f"{k[4:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("end_")) or "-"
    bp_min = float(c.get("bp_ms", 0.0)) / max(1e-9, win_s) * 60.0
    extra = (f"bp_ms_per_min={bp_min:.0f} slot_gen_mismatch={int(c.get('slot_gen_mismatch', 0))} slot_gen_unknown={int(c.get('slot_gen_unknown', 0))} "f"idle_ms_per_min={per_min:.0f} switches={n} grant_ext={int(c.get('grant_ext', 0))} finish_in_run={int(c.get('finish_in_run', 0))} "
             f"join={int(c.get('join', 0))} leave={int(c.get('leave', 0))} stock_empty={int(c.get('stock_empty', 0))} "
             f"stock_share_cut={int(c.get('stock_share_cut', 0))} kv_short_grant={int(c.get('kv_short_grant', 0))} "
             f"kv_reserve_refused={int(c.get('kv_reserve_refused', 0))} ends={ends}")
    if bp_min > TARGET_BP_MS_PER_MIN:
        return "IMPL_GAP", f"engine back-pressure {bp_min:.0f} ms/min (target <= {TARGET_BP_MS_PER_MIN:.0f}; the consumer is ring - lag rounds behind)", extra
    if n == 0:
        return "OK", "no RUN switch with a clean idle sample in the window", extra
    if per_min <= TARGET_IDLE_MS_PER_MIN:
        return "OK", f"{per_min:.0f} ms/min of host idle at RUN switches (target <= {TARGET_IDLE_MS_PER_MIN:.0f}; before: {BASELINE_TEXT})", extra
    return "IMPL_GAP", f"{per_min:.0f} ms/min of host idle at RUN switches over {n} switches (target <= {TARGET_IDLE_MS_PER_MIN:.0f}; before: {BASELINE_TEXT})", extra


def _fe() -> None:
    if _S["fe"]:
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "host_idle_ms_per_min", TARGET_IDLE_MS_PER_MIN, 0.0, cost="scheduler thread: O(1) per consumed round; the KV stock is reserved once at the offer (grant 256, no extension in the loop)",
                    physics_src="RUN switches only for errors / idleness (Zielbild S-E1: host idle at switches 0)", verdict_fn=_verdict)
        _S["fe"] = True
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note(name: str, n: int = 1) -> None:
    if not on():
        return
    try:
        c = _S["counts"]
        c[name] = c.get(name, 0) + int(n)
        _fe()
        from flliper.srt import feature_effect as fe

        fe.count(FE_NAME, name, float(n))
    except Exception:  # noqa: BLE001
        pass


def note_end(why: str) -> None:
    if not on():
        return
    try:
        _S["ends"][why] = _S["ends"].get(why, 0) + 1
        _fe()
        from flliper.srt import feature_effect as fe

        fe.count(FE_NAME, f"end_{why}", 1.0)
    except Exception:  # noqa: BLE001
        pass


def note_idle(ms: float) -> None:
    """The card idle (ms) of one RUN switch the host caused (RUNGAP's end + proc + pass + start)."""
    if not on():
        return
    try:
        _S["idle_ms"] += float(ms)
        _S["idle_n"] += 1
        _fe()
        from flliper.srt import feature_effect as fe

        fe.count(FE_NAME, "idle_ms", float(ms))
        fe.count(FE_NAME, "idle_n", 1.0)
        fe.observe(FE_NAME, float(ms), "metric")
    except Exception:  # noqa: BLE001
        pass


def note_consume(rows: int, ms: float, gap_ms: Optional[float]) -> None:
    """ZP-20 (Zielbild, new acceptance from S-E1): the consumer's cost per consumed round by bs (p50 <= 50 % of the card's round) and the longest pause
    between two consumed rounds of a RUN (< the ring's slack). FE decodeown components consume_ms_bs<n>."""
    if not on():
        return
    try:
        lst = _S["consume"].setdefault(int(rows), [])
        lst.append(float(ms))
        if len(lst) > 512:
            del lst[:256]
        if gap_ms is not None and gap_ms > _S["gap_max"]:
            _S["gap_max"] = float(gap_ms)
        _fe()
        from flliper.srt import feature_effect as fe

        fe.observe(FE_NAME, float(ms), f"consume_ms_bs{int(rows)}")
    except Exception:  # noqa: BLE001
        pass


def note_switch(compose_us: Optional[int], lag_rounds: Optional[int]) -> None:
    """Review M4 (design rules 3b): the composer's scheduler-thread time per composition (``compose_us``) and how many rounds the engine moved on between the compose's
    estimate of the switch round and the round it really took (``lag_rounds`` = S - S_est). Lists bounded; p50 / p90 in the FORMHP-DECODEOWN line."""
    try:
        for key, v in (("compose_us", compose_us), ("switch_lag", lag_rounds)):
            if v is not None:
                lst = _S[key]
                lst.append(int(v))
                if len(lst) > 512:
                    del lst[:256]
    except Exception:  # noqa: BLE001
        pass


def _q(xs: Any, q: float) -> float:
    if not xs:
        return 0.0
    v = sorted(xs)
    return float(v[min(len(v) - 1, int(round(q * (len(v) - 1))))])


def note_ring(ring: int, lag: int) -> None:
    """The ring depth and the lag of the RUN driver (once per RUN start): the ring's slack is (ring - lag) card rounds."""
    _S["ring"], _S["lag"] = int(ring), int(lag)


def probe_due() -> int:
    """The 1-based probe number when this round's BPPROBE is to be built and logged (the first 24 rounds of the process and every 2048th), else 0 --
    one integer add per RUN round, so the caller builds the 8-tuple only on a sampled round."""
    if not on():
        return 0
    try:
        _S["probe_n"] = int(_S.get("probe_n", 0)) + 1
        n = _S["probe_n"]
        return n if (n <= 24 or n % 2048 == 0) else 0
    except Exception:  # noqa: BLE001
        return 0


def bp_probe(n: int, r: int, spin_ms: float, tag_bp_ms: float, tag_lag_ms: float, lag_ms: float, bp_ms: float, consumed: int, next_round: int) -> None:
    """230v7j question 'what does bp_ms_per_min count': the raw numbers of ONE sampled round (``probe_due``) -- spin (bp + lag spin), the two tag stamps, the lag
    wait (tag_lag - tag_bp), the back-pressure wait (spin - lag) and the ring occupancy (next_round - consumed: back-pressure can only bind at the ring depth)."""
    if not on():
        return
    try:
        logger.info("%s BPPROBE n=%d round=%d spin_ms=%.3f tag_bp_ms=%.3f tag_lag_ms=%.3f lag_wait_ms=%.3f bp_wait_ms=%.3f ring_occupancy=%d (bp can only be a real engine wait at occupancy == ring %d)",
                    MARK, n, r, spin_ms, tag_bp_ms, tag_lag_ms, lag_ms, bp_ms, int(next_round) - int(consumed), int(_S.get("ring", 0)))
    except Exception:  # noqa: BLE001
        pass


def note_bp(rows: int, ms: float, lag_ms: float = 0.0) -> None:
    """The engine's back-pressure wait of one round (no free ring slot: the consumer is ring - lag rounds behind). Acceptance: <= TARGET_BP_MS_PER_MIN."""
    if not on():
        return
    try:
        _S["lag_ms"] = float(_S.get("lag_ms", 0.0)) + max(0.0, float(lag_ms))
        if ms <= 0.0:
            return
        _S["bp_ms"] += float(ms)
        _S["bp_by_bs"][int(rows)] = _S["bp_by_bs"].get(int(rows), 0.0) + float(ms)
        _fe()
        from flliper.srt import feature_effect as fe

        fe.count(FE_NAME, "bp_ms", float(ms))
    except Exception:  # noqa: BLE001
        pass


def ring_slack_ms(rows: int) -> float:
    """The ring's slack at ``rows`` rows: (ring - lag) rounds of the best card round of that bs (a conservative lower bound: a slower card gives more)."""
    from flliper.srt.speculative import formhp_round_run as _rr

    return max(0, int(_S["ring"]) - int(_S["lag"])) * _rr.best_round_ms(int(rows))


def slack_violation() -> Optional[str]:
    """Acceptance (Zielbild 2, ZP-20): the longest consumer pause < the ring's slack. A pause at or past the slack of the smallest bs seen is a
    DEFECT (the engine's back-pressure waited on the consumer); returns the text or None."""
    if not _S["ring"] or not _S["consume"]:
        return None
    lo = min(ring_slack_ms(b) for b in _S["consume"])
    if _S["gap_max"] >= lo > 0:
        return f"consume_gap_max {_S['gap_max']:.1f} ms >= ring slack {lo:.0f} ms (ring {_S['ring']} - lag {_S['lag']} rounds at the best card round of the smallest bs seen)"
    return None


def note_round() -> Optional[str]:
    """One consumed RUN round; the line every ``every()`` rounds (returns it, for the tests)."""
    if not on():
        return None
    try:
        now = time.monotonic()
        if _S["t0"] is None:
            _S["t0"] = _S["last_t"] = now
        _S["rounds"] += 1
        if _S["rounds"] - _S["last_rounds"] < every():
            return None
        dt = max(1e-9, now - (_S["last_t"] or now))
        cur, last = dict(_S["counts"]), _S["last_counts"]
        delta = ",".join(f"{k}={v - last.get(k, 0)}" for k, v in sorted(cur.items()) if v - last.get(k, 0)) or "-"
        ends = ",".join(f"{k}:{v}" for k, v in sorted(_S["ends"].items())) or "-"
        total = max(1e-9, now - _S["t0"])
        line = (f"{MARK} rounds={_S['rounds']} (+{_S['rounds'] - _S['last_rounds']}) window_s={dt:.1f} since_last[{delta}] ends_total[{ends}] "
                f"host_idle_ms_per_min={_S['idle_ms'] / total * 60.0:.0f} switches={_S['idle_n']} "
                f"consume_ms_p50={{{','.join(f'bs{k}:{sorted(v)[len(v) // 2]:.2f}' for k, v in sorted(_S['consume'].items()) if v)}}} consume_gap_max_ms={_S['gap_max']:.1f} "
                f"ring={_S['ring']} lag={_S['lag']} ring_slack_ms={{{','.join(f'bs{k}:{ring_slack_ms(k):.0f}' for k in sorted(_S['consume']))}}} "
                f"bp_ms_per_min={_S['bp_ms'] / total * 60.0:.0f} (target <= {TARGET_BP_MS_PER_MIN:.0f}) lag_wait_ms_per_min={float(_S.get('lag_ms', 0.0)) / total * 60.0:.0f} (the CARD-bound wait, expected "
                f"to be most of the time) "
                f"compose_ms_p50/p90={_q(_S['compose_us'], .5) / 1e3:.2f}/{_q(_S['compose_us'], .9) / 1e3:.2f}(n={len(_S['compose_us'])}) "
                f"switch_lag_rounds_p50/max={_q(_S['switch_lag'], .5):.0f}/{max(_S['switch_lag'] or [0])} (S-E1: finish_in_run = rows finished with the RUN going on, "
                "grant_ext = (retired counter: the stock is reserved once at the offer), join / leave = composition changes without a RUN end, defer_* = the KV release "
                f"list; target host idle <= {TARGET_IDLE_MS_PER_MIN:.0f} ms/min, before: {BASELINE_TEXT})")
        _S["last_rounds"], _S["last_t"], _S["last_counts"] = _S["rounds"], now, cur
        logger.info("%s", line)
        viol = slack_violation()
        if viol is not None:
            _S["slack_viol"] += 1
            if now - _S["slack_warn_t"] >= 60.0:   # one DEFECT line per minute (the counter keeps the rest)
                _S["slack_warn_t"] = now
                logger.error("%s DEFECT ring_slack %s n=%d (S-E1 step 1: a consumer pause longer than the ring's slack stalls the card; the fix is the consumer's work per round / "
                             "the thread that held the GIL, not a deeper ring)", MARK, viol, _S["slack_viol"])
        return line
    except Exception:  # noqa: BLE001
        return None


def snapshot() -> Dict[str, Any]:
    return {"counts": dict(_S["counts"]), "ends": dict(_S["ends"]), "idle_ms": _S["idle_ms"], "idle_n": _S["idle_n"], "rounds": _S["rounds"]}


# ---------------------------------------------------------------------------------------------------------------------------------
# S-E1 B3: the release list (Zielbild 1 Regel 4 / GL-5)
# ---------------------------------------------------------------------------------------------------------------------------------
#: ``DEFER["list"]`` = the open :class:`ReleaseList` while a RUN with leave-in-run is active, else None (read by
#: ``BatchResultProcessor._handle_finish_state_updated_req``: a finished request in the list's scope is added instead of released)
DEFER: Dict[str, Any] = {"list": None}

#: formhp-outofrun-1108: > 0 while ``ReleaseList.due`` runs releases INSIDE a RUN (the consumer, the engine decodes the other rows on). A turn end released
#: there must not walk the whole tree (``_pdflip_last_resort_victim`` -> ``tree_anchors``) nor spill an anchor (MAMBA-ARENA DISPLACE): 230v7m 91 % of the
#: 1380 rounds with >= 140 ms wall / >= 100 ms spin sat <= 60 log lines behind an in-RUN S108 TURN-END-L2 (median 14 lines; base rate 20 %).
#: ``flush_all`` (the RUN's end: the drain is over) is NOT in-RUN -- the deferred anchors are taken there by the existing defer-by-name retry.
IN_RUN: Dict[str, Any] = {"depth": 0, "ms": 0.0, "n": 0, "walks": 0, "walk_ms": 0.0, "spill_deferred": 0, "prime_deferred": 0, "flush": 0}
TURNEND_OUTOFRUN_ENV = "FLLIPER_FORMHP_TURNEND_OUTOFRUN"

#: formhp-outofrun-1108 B-4: the scheduler's SchedRun (``formhp_round_run_sched``, registered at its creation): a RUN is live while its batch is set --
#: also during the RUN's end flush (``_leave_close`` runs before ``st.batch = None``). Read by the whole-tree walk hook (``anchor_census.on_walk``).
RUN_LIVE: Dict[str, Any] = {"st": None}

#: formhp-outofrun-1108 B-3: the RUN-end flush on the scheduler thread, the card standing (``_leave_close``: release list flush + the deferred anchors'
#: capped service). us = its whole wall on the scheduler thread; walks = whole-tree walks on the scheduler thread inside it (Soll 0); served / spills /
#: capped / posts = deferred anchors backed there, victim releases, releases the window cap left to the next window, census jobs posted to the copier.
FLUSH: Dict[str, Any] = {"n": 0, "rel": 0, "us_sum": 0.0, "us_max": 0.0, "us_last": 0.0, "walks": 0, "served": 0, "spills": 0, "capped": 0, "posts": 0}
FLUSH_MARK = "FORMHP-RUNEND-FLUSH"


def register_run(st: Any) -> None:
    RUN_LIVE["st"] = st


def run_live() -> bool:
    """A RUN is live (its batch set) or a release runs inside one / at its end. O(1)."""
    if int(IN_RUN["depth"]) > 0 or int(IN_RUN["flush"]) > 0:
        return True
    st = RUN_LIVE["st"]
    return st is not None and getattr(st, "batch", None) is not None


def run_end_flush_active() -> bool:
    return int(IN_RUN["flush"]) > 0


class _FlushCtx:
    __slots__ = ("rel",)

    def __init__(self) -> None:
        self.rel = 0


@contextmanager
def run_end_flush():
    """formhp-outofrun-1108 B-3: one RUN-end flush on the scheduler thread (between two RUNs, the card stands). Opens the anchor census WINDOW (the cap of
    victim releases: ``anchor_census.window``), times the whole of it in us and books the FORMHP-RUNEND-FLUSH line (first 16, every power of two, and
    every flush that walked the tree -- Soll 0 -- as a WARNING)."""
    ac = None
    try:
        from flliper.srt.pdflip import anchor_census as ac
    except Exception:  # noqa: BLE001 -- no census module: the flush as before, still timed
        ac = None
    c0 = dict(ac.C) if ac is not None else {}
    ctx = _FlushCtx()
    IN_RUN["flush"] = int(IN_RUN["flush"]) + 1
    t0 = time.perf_counter()
    try:
        if ac is not None:
            with ac.window("run_end"):
                yield ctx
        else:
            yield ctx
    finally:
        us = (time.perf_counter() - t0) * 1e6
        IN_RUN["flush"] = int(IN_RUN["flush"]) - 1
        d = {k: int(ac.C.get(k, 0)) - int(c0.get(k, 0)) for k in ("walks_sched", "served", "spills", "capped", "posts", "lost")} if ac is not None else {}
        FLUSH["n"] = int(FLUSH["n"]) + 1
        FLUSH["rel"] = int(FLUSH["rel"]) + int(ctx.rel)
        FLUSH["us_sum"] = float(FLUSH["us_sum"]) + us
        FLUSH["us_max"] = max(float(FLUSH["us_max"]), us)
        FLUSH["us_last"] = us
        for k in ("served", "spills", "capped", "posts"):
            FLUSH[k] = int(FLUSH[k]) + int(d.get(k, 0))
        FLUSH["walks"] = int(FLUSH["walks"]) + int(d.get("walks_sched", 0))
        n = int(FLUSH["n"])
        walked = int(d.get("walks_sched", 0)) > 0
        if n <= 16 or (n & (n - 1)) == 0 or walked or int(d.get("lost", 0)) > 0:
            (logger.warning if walked else logger.info)(
                "%s n=%d us=%.0f rel=%d anchors_served=%d spills=%d capped=%d walks=%d (Soll 0) jobs_posted=%d lost_backups=%d open_deferred=%s "
                "us_max=%.0f us_mean=%.0f (formhp-outofrun-1108 B-3: the RUN-end flush on the scheduler thread, card standing; the census runs on the "
                "copier, the victim releases are capped per window, the rest goes to the next window -- nothing dropped)",
                FLUSH_MARK, n, us, int(ctx.rel), int(d.get("served", 0)), int(d.get("spills", 0)), int(d.get("capped", 0)),
                int(d.get("walks_sched", 0)), int(d.get("posts", 0)), int(ac.C.get("lost", 0)) if ac is not None else 0,
                "-" if ac is None else str(ac.C.get("open", "-")), float(FLUSH["us_max"]), float(FLUSH["us_sum"]) / max(1, n))


def flush_str() -> str:
    """The RUN-end flush figures for the FORMHP-CXXRUN sched line."""
    n = int(FLUSH["n"])
    return (f"run_end_flush=n:{n},us_max:{float(FLUSH['us_max']):.0f},us_mean:{float(FLUSH['us_sum']) / max(1, n):.0f},rel:{int(FLUSH['rel'])},"
            f"walks:{int(FLUSH['walks'])},served:{int(FLUSH['served'])},spills:{int(FLUSH['spills'])},capped:{int(FLUSH['capped'])},"
            f"jobs:{int(FLUSH['posts'])}")


def turnend_outofrun_on() -> bool:
    """formhp-outofrun-1108 (default ON): an in-RUN turn end defers its anchor spill / anchor prime (each a whole-tree walk) by name to the next turn end
    outside the RUN (the RUN's end flush, the idle sweep, the flush). 0/false/off/no = the walk inside the RUN as before."""
    return str(os.environ.get(TURNEND_OUTOFRUN_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def in_run_release_active() -> bool:
    """True while a release runs inside a RUN (``ReleaseList.due``). O(1)."""
    return int(IN_RUN["depth"]) > 0


def note_in_run_walk(ms: float) -> None:
    """A whole-tree walk of a turn end inside the RUN (only with FLLIPER_FORMHP_TURNEND_OUTOFRUN=0): counted for the in_run line (Soll 0)."""
    IN_RUN["walks"] = int(IN_RUN["walks"]) + 1
    IN_RUN["walk_ms"] = float(IN_RUN["walk_ms"]) + float(ms)


def note_in_run_deferred(what: str) -> None:
    """formhp-outofrun-1108: ``what`` (spill / prime) of an in-RUN turn end deferred by name to the next turn end outside the RUN."""
    k = f"{what}_deferred"
    IN_RUN[k] = int(IN_RUN.get(k, 0)) + 1
    note(f"turnend_{what}_deferred_in_run")


def in_run_str() -> str:
    """The in-RUN turn-end figures for the FORMHP-CXXRUN sched line: releases inside the RUN (n/ms), whole-tree walks there (n/ms, Soll 0), deferred spills / primes."""
    return (f"rel={int(IN_RUN['n'])}/{float(IN_RUN['ms']):.0f}ms walks={int(IN_RUN['walks'])}/{float(IN_RUN['walk_ms']):.0f}ms "
            f"spill_deferred={int(IN_RUN['spill_deferred'])} prime_deferred={int(IN_RUN['prime_deferred'])}")
#: GL-5 key length: the first tokens of a deferred request's prompt; a waiting request whose prompt starts the same may hit its prefix
KEY_TOKENS = 64


class ReleaseList:
    """The KV release of a request that finished while its row is still in the running program (S-E1 B3). ``add`` at the finish (the consumer);
    ``seal(r_last)`` when the row's last round is known (the switch round - 1, or the RUN's last issued round); ``due(D)`` runs every sealed
    entry whose ``r_last`` the card has completed (``D`` = the last consumed round: published = completed); ``flush_all`` at a RUN end.

    GL-5 (agent follow-up turns arrive within a few ms; a match that misses a request still in the list re-prefills 100k+ tokens): the radix
    insert is part of the release, so :meth:`matches` tells the scheduler that a WAITING request may hit a deferred prefix -- its admission
    (the RUN end for it) then waits until the entry is released (at most ``lag`` rounds), the loop never waits. The test is O(deferred) tuple
    compares of ``KEY_TOKENS`` tokens, no tree walk."""

    def __init__(self, covers: Any = None):
        self.items: list = []       # [req, fn, r_last | None, key, t_add]
        self.covers_fn = covers
        self.added = self.ran = self.holds = 0
        self.max_pending = 0

    def covers(self, req: Any) -> bool:
        return bool(self.covers_fn is None or self.covers_fn(req))

    def __len__(self) -> int:
        return len(self.items)

    def add(self, req: Any, fn: Any, gl5: bool = True) -> None:
        """``gl5=False`` (formhp-yarnstage-run-1108: a stage crossing's retract inserts nothing into the tree): no GL-5 key, no admission hold."""
        ids = getattr(req, "origin_input_ids", None) or ()
        self.items.append([req, fn, None, _gl5_key(ids) if gl5 else None, time.monotonic()])
        self.added += 1
        self.max_pending = max(self.max_pending, len(self.items))
        note("defer_release")

    def seal(self, r_last: int, only: Any = None) -> int:
        """Give every open entry (or, with ``only``, the entries of exactly those requests -- review H1: a row that is still in the running successor composition
        is NOT sealed by a switch) its last round."""
        keep = None if only is None else [id(r) for r in only]
        n = 0
        for it in self.items:
            if it[2] is None and (keep is None or id(it[0]) in keep):
                it[2] = int(r_last)
                n += 1
        return n

    def due(self, done_round: int) -> int:
        """Run every sealed entry with r_last <= done_round (in add order)."""
        if not self.items:
            return 0
        keep, run = [], []
        for it in self.items:
            (run if it[2] is not None and it[2] <= int(done_round) else keep).append(it)
        self.items = keep
        if not run:
            return 0
        # formhp-outofrun-1108: these releases run INSIDE the RUN (the engine decodes the other rows on): the turn end's tree walks are deferred (IN_RUN)
        IN_RUN["depth"] = int(IN_RUN["depth"]) + 1
        t0 = time.perf_counter()
        try:
            return self._run(run)
        finally:
            IN_RUN["depth"] = int(IN_RUN["depth"]) - 1
            IN_RUN["n"] = int(IN_RUN["n"]) + len(run)
            IN_RUN["ms"] = float(IN_RUN["ms"]) + (time.perf_counter() - t0) * 1e3

    def flush_all(self) -> int:
        run, self.items = self.items, []
        return self._run(run)

    def _run(self, run: list) -> int:
        for it in run:
            it[1]()                 # a failing release is the caller's error, exactly as the inline release was
            self.ran += 1
            note("defer_flush")
        return len(run)

    def matches(self, waiting: Any) -> bool:
        """GL-5: may a WAITING request hit the prefix of a deferred request? Review N1 (review 07.11.): the key is the deferred prompt's length plus its first and
        last KEY_TOKENS tokens (was only the first 64: a shared system prompt matched nearly everything and held every waiting request); the waiting request
        must carry the deferred prompt as its prefix (same head, same tokens at the deferred length). O(deferred x KEY_TOKENS) compares, no tree walk."""
        if not self.items:
            return False
        keys = [it[3] for it in self.items if it[3]]
        if not keys:
            return False
        for w in waiting or ():
            ids = getattr(w, "origin_input_ids", None)
            if not ids:
                continue
            for n, head, tail in keys:
                if len(ids) >= n and tuple(ids[:len(head)]) == head and tuple(ids[n - len(tail):n]) == tail:
                    return True
        return False


def _gl5_key(ids: Any) -> Any:
    """(length, first KEY_TOKENS, last KEY_TOKENS) of a prompt; None for an empty one."""
    n = len(ids)
    if n == 0:
        return None
    return (n, tuple(ids[:KEY_TOKENS]), tuple(ids[max(0, n - KEY_TOKENS):n]))


# ---------------------------------------------------------------------------------------------------------------------------------
# S-E1 step 3 / s-e3 C.15: the decode window's LENT landing wait (formhp_xchg_kernels.cu formhp_lent_wait) -- configuration and effect line
# ---------------------------------------------------------------------------------------------------------------------------------
import ctypes  # noqa: E402


class LentCfgC(ctypes.Structure):  # FormhpLentCfg
    _fields_ = [("land_gen", ctypes.c_uint64), ("ret_gen_open", ctypes.c_uint64), ("stats", ctypes.c_uint64), ("spin_max_ns", ctypes.c_uint64),
                ("lent_code", ctypes.c_uint32), ("experts", ctypes.c_uint32), ("pad_", ctypes.c_uint32 * 2)]


LENT_STAT_NAMES = ("lookups", "spun", "spin_ns", "giveups", "max_ns")


def lent_decode_configure(lib: Any, *, land_gen: int, ret_gen_open: int, stats: int, lent_code: int, experts: int, spin_max_ns: int = 0) -> LentCfgC:
    """Hand the put kernels' LENT landing wait its words (device-visible addresses, once at the boot BEFORE any window is captured or replayed): ``land_gen`` u32 [layers * experts],
    ``ret_gen_open`` u32 (the commit op's word), ``stats`` u64 [5] (:data:`LENT_STAT_NAMES`), ``lent_code`` = formhp_placement.lent_tier(n_peers) (0 = off). The caller keeps the
    returned struct. ``lent_decode_ready`` is NOT set here: only the device-tested path sets it."""
    cfg = LentCfgC(int(land_gen), int(ret_gen_open), int(stats), int(spin_max_ns), int(lent_code), int(experts), (ctypes.c_uint32 * 2)(0, 0))
    rc = int(lib.formhp_xchg_lent_config(ctypes.byref(cfg)))
    if rc != 0:
        raise RuntimeError(f"formhp_xchg_lent_config returned {rc}")
    return cfg


class LentSpin:
    """The effect line of the LENT landing wait: ``report()`` reads the device-visible stats (u64 [5]) lagged, books the deltas, writes ``FORMHP-DECODEOWN LENT`` at most once per
    ``every`` seconds (lookups with LENT per minute, the mean and the longest spin per lookup that had to wait, give-ups) and names a give-up a DEFECT ("a decode lookup of a loaned
    expert gave up: its contribution is missing"); ``on_giveup(n)`` lets the owner end the RUN (never a hang, never silent)."""

    def __init__(self, stats_ptr: int, every: float = 30.0, on_giveup: Any = None):
        self.arr = (ctypes.c_uint64 * 5).from_address(int(stats_ptr))
        self.last = [0] * 5
        self.t0 = self.t_line = time.monotonic()
        self.every = float(every)
        self.on_giveup = on_giveup
        self.total = [0] * 5

    def report(self) -> Optional[str]:
        cur = [int(self.arr[i]) for i in range(5)]
        d = [max(0, c - l) for c, l in zip(cur, self.last)]
        self.last = cur
        for i in range(5):
            self.total[i] = cur[i]
        for k, n in zip(LENT_STAT_NAMES, d):
            if n and k != "max_ns":
                note("lent_" + k, n)
        if d[3]:
            logger.error("%s DEFECT lent_giveup n=%d total=%d (a decode lookup of a loaned expert gave up waiting for its landing or met no open return list: its contribution is "
                         "missing -- the RUN ends)", MARK, d[3], cur[3])
            if self.on_giveup is not None:
                try:
                    self.on_giveup(d[3])
                except Exception:  # noqa: BLE001
                    pass
        now = time.monotonic()
        if now - self.t_line < self.every:
            return None
        self.t_line = now
        mins = max(1e-9, (now - self.t0) / 60.0)
        line = (f"{MARK} LENT lookups_per_min={cur[0] / mins:.0f} spun_lookups={cur[1]} spin_us_mean={(cur[2] / max(1, cur[1])) / 1e3:.1f} spin_us_max={cur[4] / 1e3:.1f} "
                f"giveups={cur[3]} (s-e3 C.15 variant B: the layer waits for the landing of a loaned expert, then computes from its slot; never CPU)")
        logger.info("%s", line)
        return line
