"""formhp-qskip-1028 FORMHP-DQH-FUNDS: a held Form B admission pass is priced again as soon as the KV funds rose enough.

DQH on the Form B host (formhp-admitlife-1028, 74f52dcef) holds a pass that built nothing until the head, the waiting or
running set, a landed prefetch, the KV stage or the seat limit changes, and at the latest every REEVAL_EVERY_PASSES (16)
passes. The admission's lifetime gate (``PrefillAdder.add_one_req``: price = extend + min(max_new, CLIP) + page + mamba
gap against ``rem_total_tokens`` = available + evictable - the running requests' decode reserve - ...) can also be
satisfied WITHOUT any of those terms moving:

* the decode reserve shrinks while the running requests decode (``min(max_new - out, CLIP) * new_token_ratio``, and the
  ratio decays) -- the funds rise by up to ``ratio`` per decoded token between two page allocations;
* tree pages become evictable without a running-set change (a write-through ack of an ended request's pages lands a
  few iterations after the running set changed, ``flush_write_through_acks``; a lock dropped by a load-back);
* the chunk room hands rows back to the pool.

A request whose margin is that small would wait up to 16 held passes for the bound (formb137 bs4: 16 x 80 ms = 1.3 s).
This term closes that: the margin of every lifetime-type refusal of the evaluated pass (``price - budget`` from the
adder's own refusal stamp, ``pdflip/d_admit_refusal.STAMP_ATTR``) is kept, the smallest one arms with the funds reading
of the end of that pass, and a held pass whose funds (allocator free + the whole tree evictable count - the decode
reserve, ``formhp_room_gate.kv_budget``: an upper bound of the adder's budget, every other term only subtracts) rose by
more than that margin (strict: the adder refuses at price >= budget) disarms DQH -- the pass is priced in that iteration. Decode noise (page-granular allocation against
a smooth reserve, a few tokens per round) stays far below a real margin, so the hold keeps its saving.

A refusal without a price/budget pair (seat count, twin pass, ...) does not arm the term: funds cannot change its verdict,
the other fingerprint terms and the 16-pass bound cover it as before. Unreadable funds = no verdict (DQH as before).

Instrument: ``FORMHP-DQH-FUNDS`` once per minute -- held passes (= skipped admission evaluations) and evaluated passes of
the minute, funds re-pricings, the armed margin and funds. Switch ``FLLIPER_FORMHP_DQH_FUNDS`` (default ON);
0 = DQH without the funds term (A/B).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("flliper.srt.managers.scheduler")

MARK = "FORMHP-DQH-FUNDS"
#: the counter line at most once per LINE_EVERY_S
LINE_EVERY_S = 60.0


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DQH_FUNDS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself, default ON
        import os

        raw = str(os.environ.get("FLLIPER_FORMHP_DQH_FUNDS", "") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


class Funds:
    """Per Form B host scheduler (``sched._formhp_dqh_funds``)."""

    def __init__(self) -> None:
        #: smallest price - budget of this evaluated pass's lifetime-type refusals (None = none so far)
        self.pass_margin: Optional[float] = None
        #: armed at the end of a pass that built nothing: (funds then, smallest margin), None = not armed
        self.armed: Optional[tuple] = None
        self.n_held = 0  # held passes (admission evaluations skipped) since the last line
        self.n_eval = 0  # evaluated passes since the last line
        self.n_rise = 0  # held passes turned into evaluations by a funds rise since the last line
        self.held_total = 0
        self.rise_total = 0
        #: formhp-dqhsoft-1106 (item 15a): when the last admission pass was EVALUATED (monotonic; None = none yet), held passes by what held them,
        #: and the held passes a free seat turned into evaluations after the soft time
        self.last_eval_t: Optional[float] = None
        self.n_seat_reprice = self.seat_reprice_total = 0
        self.held_by_reason: Dict[str, int] = {"seat_free": 0, "no_seat": 0, "unknown": 0}
        self._line_t = time.monotonic()


def get(sched: Any) -> Funds:
    f = sched.__dict__.get("_formhp_dqh_funds") if hasattr(sched, "__dict__") else None
    if f is None:
        f = Funds()
        try:
            sched._formhp_dqh_funds = f
        except Exception:  # noqa: BLE001 -- a slotted double: a fresh book per call (no arm, no verdict)
            pass
    return f


def funds(sched: Any) -> Optional[float]:
    """Allocator free + the whole tree evictable count - the running requests' decode reserve (None = unreadable)."""
    from flliper.srt import formhp_room_gate as RG

    return RG.funds_now(sched)


def pass_begin(sched: Any) -> None:
    """An admission pass is evaluated now (not held)."""
    f = get(sched)
    f.pass_margin = None
    f.n_eval += 1
    f.last_eval_t = time.monotonic()   # formhp-dqhsoft-1106: the soft time of a held head with a free seat counts from here


def note_refused(sched: Any, adder: Any, req: Any) -> None:
    """The admission did not take ``req``: keep the margin of a refusal that names a price and a budget."""
    from flliper.srt import formhp_room_gate as RG

    m = RG.refusal_margin(adder, req)  # one reading with the room memo (formhp-admitlife-1028, review K4)
    if m is None:
        return
    f = get(sched)
    f.pass_margin = m if f.pass_margin is None else min(f.pass_margin, m)


def note_pass(sched: Any, built_nothing: bool) -> None:
    """After an evaluated pass: arm with this pass's smallest margin when it built nothing."""
    f = get(sched)
    f.armed = None
    if built_nothing and f.pass_margin is not None and on():
        # K4c: armed with the margin even when the funds are unreadable now; rose() takes the first reading as the base
        f.armed = (funds(sched), f.pass_margin)
    f.pass_margin = None


def rose(sched: Any) -> bool:
    """True = the funds rose by more than the armed margin since the held pass was armed (price it now)."""
    f = get(sched)
    if f.armed is None or not on():
        return False
    from flliper.srt import formhp_room_gate as RG

    now = RG.funds_now(sched)
    if f.armed[0] is None:
        f.armed = RG.funds_base(f.armed, now)  # K4c: the first readable funds are the base, not a rise
        return False
    return RG.funds_rose(f.armed, now)


def soft_on() -> bool:
    """``FLLIPER_FORMHP_DQH_SEAT_SOFT`` (default on): a held head with a FREE seat is priced again after one decode round (soft time), not after 16 passes."""
    from flliper.srt.environ import envs

    return _on(envs.FLLIPER_FORMHP_DQH_SEAT_SOFT)


def _on(field: Any) -> bool:
    """A registered EnvBool, read with the old spelling kept: "off" (which EnvBool does not parse) is off, like "0" / "false" / "no"."""
    import os

    if str(os.environ.get(field.name, "") or "").strip().lower() == "off":
        return False
    return bool(field.get())


def _seat_free(sched: Any) -> Optional[bool]:
    try:
        rb = getattr(sched, "running_batch", None)
        n = len(rb.reqs) if rb is not None else 0
        return int(sched.get_num_allocatable_reqs(n)) > 0
    except Exception:  # noqa: BLE001 -- unreadable: unknown (no reprice for it)
        return None


def seat_free_reprice(sched: Any, dqh: Any, now: Optional[float] = None) -> bool:
    """formhp-dqhsoft-1106 (item 15a: DQH held=238 against evaluated=391 -- 52 % of the passes of a window ran without a new
    admission pricing -- with a seat free all the time; one head waited 149.5 s): "a seat is free" is its own reason to price the head again. A held head that
    waits beside a free decode seat is priced again once the last EVALUATED pass is older than one decode round (the soft time = the smoothed FORMHP-DSTEP
    round, formhp_phase_choice_effect.round_ewma_ms); the hold's fingerprint is dropped so the pass runs. True = disarmed (price it now). The hold still
    holds inside that round (the 16-pass bound stays the outer limit for no free seat)."""
    if not (on() and soft_on()):
        return False
    q = getattr(sched, "waiting_queue", None)
    if not q:
        return False
    f = get(sched)
    t = time.monotonic() if now is None else float(now)
    if f.last_eval_t is None:
        f.last_eval_t = t
        return False
    try:
        from flliper.srt import formhp_phase_choice_effect as _pc

        soft_s = _pc.round_ewma_ms() / 1000.0
    except Exception:  # noqa: BLE001 -- the registered fallback round
        soft_s = 0.055
    if t - f.last_eval_t < soft_s:
        return False
    if _seat_free(sched) is not True:
        return False
    f.armed = None
    f.n_seat_reprice += 1
    f.seat_reprice_total += 1
    f.last_eval_t = t
    try:
        dqh.state.fingerprint = None
    except Exception:  # noqa: BLE001
        pass
    return True


def before_hold(sched: Any, dqh: Any) -> bool:
    """The elif chain, before DQH decides: a funds rise disarms DQH (the pass is priced this iteration). True = disarmed."""
    if not rose(sched):
        return False
    f = get(sched)
    f.armed = None
    f.n_rise += 1
    f.rise_total += 1
    try:
        dqh.state.fingerprint = None
    except Exception:  # noqa: BLE001
        pass
    return True


def note_held(sched: Any) -> None:
    f = get(sched)
    f.n_held += 1
    f.held_total += 1
    free = _seat_free(sched)   # formhp-dqhsoft-1106: held by what -- with a free seat (the case the soft time reprices) or with none (a hold that costs nothing)
    f.held_by_reason["seat_free" if free is True else ("no_seat" if free is False else "unknown")] += 1
    line(sched)


def line(sched: Any, now: Optional[float] = None) -> None:
    f = get(sched)
    t = time.monotonic() if now is None else now
    if t - f._line_t < LINE_EVERY_S:
        return
    span = t - f._line_t
    f._line_t = t
    armed = "-" if f.armed is None else (f"funds={'-' if f.armed[0] is None else format(f.armed[0], '.0f')} "
                                         f"margin={f.armed[1]:.0f}")
    logger.info("%s held=%d evaluated=%d funds_reprice=%d in %.0f s (total held=%d reprice=%d) armed=%s seat_free_reprice=%d (total %d) held_by_reason=%s -- a held pass "
                "skips the admission pricing of the waiting queue (match, X gate, adder); it is priced again on a "
                "head/waiting/running/KV-stage/seat change, when the KV funds rose by the smallest refusal margin, and "
                "at the latest every 16 passes; formhp-dqhsoft-1106: a head beside a FREE seat is priced again after one decode round (seat_free_reprice, "
                "FLLIPER_FORMHP_DQH_SEAT_SOFT=0 = off); held_by_reason = what the held passes had: a free seat / none)", MARK, f.n_held, f.n_eval, f.n_rise,
                span, f.held_total, f.rise_total, armed, f.n_seat_reprice, f.seat_reprice_total, dict(f.held_by_reason))
    f.n_held = f.n_eval = f.n_rise = f.n_seat_reprice = 0
    f.held_by_reason = {"seat_free": 0, "no_seat": 0, "unknown": 0}
