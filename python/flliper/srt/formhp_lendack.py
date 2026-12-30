# SPDX-License-Identifier: Apache-2.0
"""formhp-lendack-1108 ROOM-WANT: a refused prefill chunk room keeps the swap cascade's long-ack records back until the next room decision.

Befund 230v7n (boot ..._1108_104739, code 2cfdde218): 63 chunk rooms refused "the last table record is not acked by both peers yet"
(FORMHP-CHUNK-ROOM ... -> ElasticRefused), each one a 64-row pass instead of 2-16k rows. The ack bell (formhp-taktfix-1108) never waited
once (``ackbell=waits:0`` in every FORMHP-SWAP-SUMMARY): the record open at the decision was not a PREPARE. The table-ack instrument
(FEATURE-EFFECT name=table-ack) splits it: COMMIT acks p90 12-38 ms in every window, LAND acks p90 1.5-3.8 s in 8 of 10 windows (a flip
job's LAND goes out beside its up staging -- ``_start_stage_up`` -- and the V100 seat acks it only when its swap thread converted the
incoming experts; job_s 2-10 s). The refusals cluster in exactly those windows (-> job 25 commit=flip ->
job 28 -> job 29 record 3 = job 1's LAND open over 7 decisions). ``hold(True)`` after a refused grow only stops a
NEW job and ``scheduler_tick`` releases it at every tick start; a job in flight kept sending its PREPARE / LAND / COMMIT, so the next
decision found the next record open.

The order fixed at the cause: a chunk room refused because the channel is busy sets ``drv.room_wanted`` (monotonic time); the start of
the NEXT room decision clears it (``next_decision``). In between the cascade starts no job and sends no PREPARE, no LAND and no first
COMMIT part (``defer``) -- the records whose ack could be open when the room asks again. A V100 ROOM job (``job.room``: the lend's own
victims) is never held. Decode: nothing is added to a round; the cascade only does LESS while the flag stands (one float compare per
advance). A flag no decision clears (the prefill ended without another ask) lapses after FLLIPER_FORMHP_LENDACK_BOUND_S, checked when the
cascade asks -- no timer, no tick.

The hand-back's fill land is the same kind of consumer (230v7n: "FORMHP-ROOM-HANDBACK still open 5060 ms ... wait=the last
table record is not acked by both peers yet", then 1531-2333 cold lookups per decode round): its ask (``ready_nowait``, never waits) ends
the previous hold and, refused for the channel, sets it again (``who="handback"``) -- the land goes first once the record is acked.

Switch ``FLLIPER_FORMHP_LENDACK`` (default ON; 0 = the cascade as before, the refusal text still names the record).
Instrument: the refusal reason names the open record (kind, number, age, unacked seats) and the episode (``lendack ...``) in the
FORMHP-CHUNK-ROOM line; a granted lend after refusals appends ``lendack: granted after N refused decision(s) ...``."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-LENDACK"
ENV = "FLLIPER_FORMHP_LENDACK"
BOUND_ENV = "FLLIPER_FORMHP_LENDACK_BOUND_S"
KIND_NAMES = {0: "COMMIT", 1: "PREPARE", 2: "LAND"}

#: boot totals (never reset): refusals by kind of the open record, deferred cascade steps by kind, the episodes
STATS: Dict[str, int] = {"refused": 0, "refused_COMMIT": 0, "refused_PREPARE": 0, "refused_LAND": 0, "refused_other": 0,
                         "want_set": 0, "cleared_next": 0, "expired": 0, "granted": 0,
                         "defer_job": 0, "defer_prepare": 0, "defer_land": 0, "defer_commit": 0,
                         "prep_waits": 0, "prep_hits": 0, "want_handback": 0, "refused_handback": 0, "cleared_chain_end": 0,
                         "want_repeat": 0, "prep_looks_decode": 0, "prep_look_hits": 0, "held_rounds": 0, "episodes_lapsed": 0}
#: ages (ms since send) of the open record at each ack refusal, the wanted -> granted spans, the PREPARE waits (bounded windows)
AGES_MS: List[float] = []
GRANT_MS: List[float] = []
PREP_WAIT_MS: List[float] = []
HELD_COLD: List[float] = []    # review 230v7q (3): cold lookups per decode round while a hold stands
HELD_MS: List[float] = []      # review A1: room holds ended by chain_end (ms held)
EXPIRED_MS: List[float] = []   # review A1: holds that only the bound ended (ms)
#: the running episode: first refusal time + refusals since (reset at a grant) + the LAST refusal ("t_last": the hold an actually waiting
#: round pays; the boot f0c90c054c 19062 ms were one episode across passes WITHOUT an ask -- the real hold was the span from the last refusal, 3584 ms)
EP: Dict[str, Any] = {"t0": None, "n": 0, "t_last": None}


def _lapse_episode() -> None:
    """End the running room episode: the asks kept coming without a grant, and the gap between the last refusal and NOW is what mattered. Counted
    once per ended episode (formhp-vramnext-1111)."""
    if EP["t0"] is not None:
        EP["t0"], EP["n"], EP["t_last"] = None, 0, None
        STATS["episodes_lapsed"] = STATS.get("episodes_lapsed", 0) + 1


def decision_ok(clock=time.monotonic) -> None:
    """formhp-vramnext-1111: a room decision that ended WITHOUT a refusal and without a grant (the room stayed as it is): the episode ends here.
    ``next_decision`` must not close it -- refusals repeat across decisions and the next ask of the SAME episode belongs to it; an episode a
    whole chain survives without ever being granted is ended by ``chain_end`` or here, counted in ``episodes_lapsed``."""
    _lapse_episode()


_CAP = 512


def on() -> bool:
    """``FLLIPER_FORMHP_LENDACK`` (default ON)."""
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def stage_plans_on() -> bool:
    """formhp-stageplan-1117: ``FLLIPER_FORMHP_STAGE_HOLD_PLANS`` unset / 1 (default ON) -- a hold set only by a refused 5090 STAGING room (``who="stage"``) does not
    defer the planning of the next job; 0 = it does, as before (bisect only)."""
    return str(os.environ.get("FLLIPER_FORMHP_STAGE_HOLD_PLANS", "1")).strip().lower() not in ("0", "false", "off", "no")


def stage_hold_live(drv: Any, clock=time.monotonic) -> bool:
    """formhp-stagepairs-1117: a refused 5090 STAGING room (``who="stage"``) still stands (within its bound, not ended by the release event)."""
    try:
        w = _wants(drv)
        t = w.get("stage")
        return t is not None and clock() - float(t) <= _bound_of(drv, "stage")
    except Exception:  # noqa: BLE001 -- unreadable: no hold
        return False


def bound_s() -> float:
    """The lapse of a ``room_wanted`` no decision cleared (default 8 s: longer than any prefill pass between two decisions)."""
    try:
        return max(0.0, float(os.environ.get(BOUND_ENV, "8.0")))
    except ValueError:
        return 8.0


def _push(buf: List[float], v: float) -> None:
    buf.append(float(v))
    if len(buf) > _CAP:
        del buf[: len(buf) - _CAP]


def _pct(buf: List[float], q: float) -> float:
    if not buf:
        return 0.0
    s = sorted(buf)
    return s[min(len(s) - 1, int(q * len(s)))]


def record_detail(ctl: Any, clock=time.monotonic, read_seats: bool = True) -> str:
    """The open record of ``ctl`` (HostControl) by name: kind, number, age since send, the seats whose ack word is still older (bounded read,
    ``_try_read_u32``; '?' when it is not answerable, '-' when not read). Read-only; called only on a refusal. ``read_seats=False`` (review A4: a
    hand-back refused tick after tick) reads no ack word."""
    kind = KIND_NAMES.get(int(getattr(ctl, "last_kind", -1)), "?")
    n = int(getattr(ctl, "n_sent", 0) or 0)
    t_sent = float(getattr(ctl, "t_sent", 0.0) or 0.0)
    age = (clock() - t_sent) * 1e3 if t_sent > 0.0 else None
    seats = "-"
    if read_seats:
        seats = "?"
        try:
            ex = getattr(ctl, "ex", None)
            rd = getattr(ex, "_try_read_u32", None)
            lay = getattr(ctl, "layout", None)
            if rd is not None and lay is not None:
                from flliper.srt.layers.moe.formhp_control import ACK_POLL_BUDGET_S
                from flliper.srt.layers.moe.formhp_exchange import seq_not_older

                miss = []
                for seat in range(int(lay.n_peers)):
                    v = rd(lay.ack_flag(seat), ACK_POLL_BUDGET_S)
                    if v is None or not seq_not_older(v, ctl.want):
                        miss.append(seat)
                seats = str(miss)
        except Exception:  # noqa: BLE001 -- an instrument
            seats = "?"
    return f"{kind} record {n}" + (f" sent {age:.0f} ms ago" if age is not None else "") + f", unacked seat(s) {seats}"


def note_refusal(ctl: Any, clock=time.monotonic, who: str = "room", drv: Any = None) -> str:
    """An ack refusal: the room's grow (counted by kind, its age kept) or the hand-back's land (review A4: its own counter, never in the
    room's numbers; the ack words read only at the first refusal of its episode). Returns the detail text for the refusal reason."""
    if who != "room":
        STATS[f"refused_{who}"] = STATS.get(f"refused_{who}", 0) + 1
        first = who not in _wants(drv)
        return record_detail(ctl, clock, read_seats=first)
    STATS["refused"] += 1
    kind = KIND_NAMES.get(int(getattr(ctl, "last_kind", -1)))
    STATS[f"refused_{kind}" if kind else "refused_other"] += 1
    t_sent = float(getattr(ctl, "t_sent", 0.0) or 0.0)
    if t_sent > 0.0:
        _push(AGES_MS, (clock() - t_sent) * 1e3)
    return record_detail(ctl, clock)


def _wants(drv: Any) -> Dict[str, float]:
    """review A6: the hold's timestamp PER consumer (room / handback) -- one never ends the other's hold."""
    d = getattr(drv, "_lendack_want", None) if drv is not None else None
    return d if isinstance(d, dict) else {}


def _sync(drv: Any, d: Dict[str, float]) -> None:
    """``drv.room_wanted`` = the newest consumer's timestamp (the one float the cascade's ``defer`` compares), 0.0 when none holds."""
    try:
        was = float(getattr(drv, "room_wanted", 0.0) or 0.0)
        drv._lendack_want = d
        drv.room_wanted = max(d.values()) if d else 0.0
        if was > 0.0 and drv.room_wanted <= 0.0:
            _cascade_event("room-want-off")   # formhp-cascadewake-1109: the cascade's deferred step may go now
    except AttributeError:
        pass


def _cascade_event(kind: str) -> None:
    try:
        from flliper.srt.layers.moe import formhp_cascade_wake as _cw

        _cw.notify(kind)
    except Exception:  # noqa: BLE001
        pass


def _bounds(drv: Any) -> Dict[str, float]:
    """formhp-pf2b-runner-1108: a consumer's own lapse (a PF2b episode holds the cascade for its whole priced duration -- its end is the
    event, the bound only the net); consumers without one use ``bound_s()``."""
    d = getattr(drv, "_lendack_bound", None) if drv is not None else None
    return d if isinstance(d, dict) else {}


def _bound_of(drv: Any, who: str) -> float:
    return float(_bounds(drv).get(who, bound_s()))


def want(drv: Any, clock=time.monotonic, who: str = "room", bound: Optional[float] = None) -> None:
    """A chunk room (``who="room"``) or the hand-back's fill land (``who="handback"``) was refused because the channel is busy: the
    cascade keeps its long-ack records back until that consumer asks again (``next_decision``)."""
    if drv is None:
        return
    now = clock()
    if who == "room":
        if EP["t0"] is None:
            EP["t0"] = now
        EP["n"] = int(EP["n"]) + 1
        EP["t_last"] = now          # formhp-vramnext-1111: the hold a waiting round pays runs from the LAST refusal, not the first
    else:
        STATS[f"want_{who}"] = STATS.get(f"want_{who}", 0) + 1
    if not on():
        return
    d = dict(_wants(drv))
    if who in d:
        # a repeated refusal of the same consumer (230v7q: the hand-back 22902x) keeps the hold's START -- the bound counts from the first
        # refusal, never refreshed; counted apart
        STATS["want_repeat"] = STATS.get("want_repeat", 0) + 1
        return
    d[who] = now
    if bound is not None:
        try:
            b = dict(_bounds(drv))
            b[who] = max(0.0, float(bound))
            drv._lendack_bound = b
        except AttributeError:
            pass
    _sync(drv, d)
    STATS["want_set"] += 1


def next_decision(drv: Any, who: str = "room") -> None:
    """The consumer ``who`` asks again: ITS hold of the previous refusal ends here (it sets it again if it is refused too)."""
    d = _wants(drv)
    if who in d:
        d = dict(d)
        t = d.pop(who)
        _sync(drv, d)
        STATS["cleared_next"] += 1
        _push(HELD_MS, (time.monotonic() - float(t)) * 1e3)  # review 230v7q (3): the hold's span also when it ends at the next ask
    elif drv is not None and not d and float(getattr(drv, "room_wanted", 0.0) or 0.0) > 0.0:
        _sync(drv, {})  # a flag set without the per-consumer map (tests, an older caller)
        STATS["cleared_next"] += 1


def chain_end(drv: Any, clock=time.monotonic) -> None:
    """review A1: the prefill chain ended (no prefill waits any more, or a decode round ran) -- the ROOM's hold ends at this event, it never
    reaches into the decode (the bound is only the net). The hand-back's own hold stays (its land asks again at every tick). The ROOM episode ends
    with the chain too (formhp-vramnext-1111): asks that kept coming over several passes without any grant are ONE lapsed episode, counted."""
    _lapse_episode()
    d = _wants(drv)
    t = d.get("room")
    if t is None:
        return
    d = dict(d)
    d.pop("room")
    _sync(drv, d)
    STATS["cleared_chain_end"] = STATS.get("cleared_chain_end", 0) + 1
    _push(HELD_MS, (clock() - float(t)) * 1e3)


def granted(clock=time.monotonic) -> Optional[str]:
    """A room grow landed: the episode's span from its first refusal (None = it landed without one). The old text stays byte-for-byte; the hold since
    the LAST refusal is appended (boot f0c90c054c: the 19062 ms span ran over passes without any ask, the real hold was 3584 ms)."""
    t0, n, t_last = EP["t0"], int(EP["n"]), EP.get("t_last")
    EP["t0"], EP["n"], EP["t_last"] = None, 0, None
    if t0 is None or n <= 0:
        return None
    ms = (clock() - float(t0)) * 1e3
    STATS["granted"] += 1
    _push(GRANT_MS, ms)
    txt = f"lendack: granted after {n} refused decision(s), {ms:.0f} ms after the first ({summary()})"
    if t_last is not None:
        txt += f" last refusal {(clock() - float(t_last)) * 1e3:.0f} ms ago"
    return txt


def _room_exempt(room: Any) -> bool:
    """formhp-central-1118 kk (P2B53 df244f9738: hand-backs 17-32 s gate=peer-ack -- the central distributor's 'place' jobs counted as room jobs here and kept
    taking the one-record control channel inside the hand-back): only the V100 ROOM's own kinds (out / back / ladder / peer-*) never wait; a 'place' job waits
    like any job. FLLIPER_FORMHP_LENDACK_PLACE_EXEMPT=1 = the old rule (every truthy room)."""
    if not room:
        return False
    if os.environ.get("FLLIPER_FORMHP_LENDACK_PLACE_EXEMPT", "0").strip().lower() in ("1", "true", "on", "yes"):
        return True
    r = str(room)
    return r != "place"


def _peer_only_place(job: Any) -> bool:
    """formhp-central-1118 mm: a central place job whose every move leaves the CPU for a partner card (no 5090 leg) -- it takes nothing a room or the 5090 needs."""
    if job is None or getattr(job, "room", None) != "place":
        return False
    mv = getattr(job, "moves", None) or ()
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as _sc

        return bool(mv) and all(int(m[2]) == int(_sc.TIER_CPU) and int(m[4]) not in (int(_sc.TIER_HOST), int(_sc.TIER_CPU)) for m in mv)
    except Exception:  # noqa: BLE001
        return False


def room_wants_only_on() -> bool:
    """formhp-central-1118 mm ``FLLIPER_FORMHP_LENDACK_PLACE_ROOM_FREE`` (default ON): the central distributor plans and its CPU -> partner jobs run while only ROOM
    wishes are open (a prefill wants rooms all the time); only the hand-back's claim holds them."""
    return os.environ.get("FLLIPER_FORMHP_LENDACK_PLACE_ROOM_FREE", "1").strip().lower() not in ("0", "false", "off", "no", "")


#: formhp-pf2b-ownswitch-1126 (242). Z1D43 (9ab28fbcc5), episode 7 (206478 tokens): "episode=7 PREP phases ms: plan 30 | book 37 | swap 57536",
#: the request took 78.8 s instead of ~46 -- 64 s of it on today's path. The booking sets the cascade's hold for the episode (formhp_pf2b_book: ``want(cascade,
#: who="pf2b", bound=2.0 * episode_s)`` = 2 x 206478 / 7411 tok/s = 55.7 s); the place swap behind it waits for the buffer-swap executor to stand clear
#: ("FORMHP-PF2B-SWAPBUILD: the buffer-swap executor still has 0 group(s) in flight and 2 published") -- and a published switch "finishes through its own cascade
#: job" (``BufSwapHost._pf2b_hold_tick``), whose COMMIT this very hold kept back: "RELOC-EV job=1516 kind=ring mode=chain moves=2 wall_ms=55812.6 work_ms=11.0 ...
#: top=gate_lendack_commit:55392". The episode waited for itself until its own net lapsed.
PF2B_OWN_ENV = "FLLIPER_FORMHP_LENDACK_PF2B_OWN_SWITCH"


def pf2b_own_switch_on() -> bool:
    """``FLLIPER_FORMHP_LENDACK_PF2B_OWN_SWITCH`` (default ON; 0 = the episode's hold keeps that commit back as before)."""
    return str(os.environ.get(PF2B_OWN_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def pf2b_waits_for(drv: Any, job: Any) -> bool:
    """Is ``job`` the cascade job a PF2b place swap is waiting for -- the running job of a driver whose buffer-swap executor stands under the PF2b hold
    (``hold_for_pf2b``: it launches nothing) with a published switch open? Read only, never raises."""
    try:
        if job is None or job is not getattr(drv, "job", None):
            return False
        bx = getattr(drv, "_bufswap", None)
        return bx is not None and getattr(bx, "pf2b_hold", None) is not None and bool(getattr(bx, "switched", None))
    except Exception:  # noqa: BLE001 -- unreadable: the hold as before
        return False


def defer(drv: Any, what: str, job: Any = None, clock=time.monotonic, central: bool = False) -> bool:
    """True = the cascade step ``what`` (job / prepare / land / commit) waits: a refused room asks again at the next decision. A RUNNING V100
    ROOM job (the lend's own victims) never waits; a flag older than ``bound_s()`` lapses here (counted ``expired``, its age in
    ``expired_ms``: the net only -- ``chain_end`` is the event)."""
    t = float(getattr(drv, "room_wanted", 0.0) or 0.0)
    if t <= 0.0 or not on():
        return False
    if job is not None and _room_exempt(getattr(job, "room", None)):
        return False
    if room_wants_only_on() and (central or _peer_only_place(job)) and "handback" not in _wants(drv):
        # formhp-central-1118 mm (P2B61 c243cef914: ONE central job in a 25 s prefill, then dropped -- defer(self, "job") held the whole distributor
        # while the prefill's room wish stood): the distributor plans (in a room it plans the partners only) and a CPU -> partner job's records go; the hand-back's
        # claim still holds both
        STATS["place_room_free"] = STATS.get("place_room_free", 0) + 1
        return False
    now = clock()
    w = _wants(drv)
    if (w and any(now - float(v) > _bound_of(drv, k) for k, v in w.items())) or (not w and now - t > bound_s()):
        d = {k: v for k, v in w.items() if now - float(v) <= _bound_of(drv, k)}
        _sync(drv, d)
        STATS["expired"] += 1
        _push(EXPIRED_MS, (now - t) * 1e3)
        if float(getattr(drv, "room_wanted", 0.0) or 0.0) <= 0.0:
            return False
    if what in ("commit", "land") and pf2b_own_switch_on() and pf2b_waits_for(drv, job):
        # formhp-pf2b-ownswitch-1126 (242): a hold that ONLY the PF2b episode stands for does not keep back the record its own place swap waits for; a room's
        # or the hand-back's wish beside it holds as before (their ask finds the channel free first)
        live = {k for k, v in w.items() if now - float(v) <= _bound_of(drv, k)} if w else set()
        if live and live <= {"pf2b"}:
            n = STATS["pf2b_own_switch_through"] = STATS.get("pf2b_own_switch_through", 0) + 1
            if n <= 3 or n % 64 == 0:
                logger.info("%s PF2B-OWN-SWITCH #%d: the %s of job %s goes out under the episode's own hold (%.0f ms old, net %.0f s) -- its place swap waits "
                            "for this switch (formhp-pf2b-ownswitch-1126)", MARK, n, what, getattr(job, "id", "?"), (now - t) * 1e3, _bound_of(drv, "pf2b"))
            return False
    if what == "job" and stage_plans_on():
        # formhp-stageplan-1117 (P2B10 f20577d118 under load: room_want_job ~800 per minute, stage_refused 11-12 per minute, jobs=0 -- every refusal of the 5090
        # staging room held EVERY new job up to the 8 s bound, also the jobs that need no 5090 staging at all: CPU -> V100 / 3080 from the form records): a hold
        # that ONLY the staging refusal stands for does not stop the planning; a job that asks staging again is refused at its own ask
        live = {k for k, v in w.items() if now - float(v) <= _bound_of(drv, k)} if w else set()
        if live and live <= {"stage"}:
            STATS["stage_plan_through"] = STATS.get("stage_plan_through", 0) + 1
            return False
    key = f"defer_{what}"
    STATS[key] = STATS.get(key, 0) + 1
    if getattr(drv, "_idle", False):
        # formhp-cascadewake-1109: deferred in the IDLE advance -- the hold ends at the room's next decision (an event) or lapses at its bound:
        # ONE deadline at the lapse, never a period
        try:
            from flliper.srt.layers.moe import formhp_cascade_wake as _cw

            _cw.arm_deadline(max(0.0, bound_s() - (now - t)), "room-want-lapse")
        except Exception:  # noqa: BLE001
            pass
    sk = getattr(drv, "skips", None)
    if isinstance(sk, dict):
        sk[f"room_want_{what}"] = sk.get(f"room_want_{what}", 0) + 1
    return True


def note_prepare_wait(ms: float, hit: bool, decode: bool = False) -> None:
    """A PREPARED room ask: waited (quiet prefill pause) or only looked (a decode live: ``decode``, no wait)."""
    if decode:
        STATS["prep_looks_decode"] = STATS.get("prep_looks_decode", 0) + 1
        if hit:
            STATS["prep_look_hits"] = STATS.get("prep_look_hits", 0) + 1
        return
    STATS["prep_waits"] += 1
    if hit:
        STATS["prep_hits"] += 1
    _push(PREP_WAIT_MS, ms)


#: formhp-pf2b-runner-1108: decode rounds' cold lookups WITHOUT any hold (the baseline) and during a PF2b episode's hold -- the extra per
#: round the held cascade costs the decode while an episode runs (FORMHP-PF2B-HELDCOLD at the episode end, boot totals in the summary)
FREE_COLD: List[float] = []
PF2B_EP: Dict[str, float] = {"rounds": 0.0, "cold": 0.0}
PF2B_TOT: Dict[str, float] = {"episodes": 0.0, "rounds": 0.0, "cold": 0.0, "extra_sum": 0.0}


def note_round_cold(drv: Any, cold: float) -> None:
    """review 230v7q (3): one decode round's cold lookups while a hold stands (``room_wanted``) -- what the held cascade costs the decode.
    formhp-pf2b-runner-1108: a round without any hold feeds the baseline, a round under the PF2b hold the episode's sum (two adds)."""
    if drv is None:
        return
    if float(getattr(drv, "room_wanted", 0.0) or 0.0) <= 0.0:
        _push(FREE_COLD, float(cold))
        return
    STATS["held_rounds"] = STATS.get("held_rounds", 0) + 1
    _push(HELD_COLD, float(cold))
    if "pf2b" in _wants(drv):
        PF2B_EP["rounds"] += 1.0
        PF2B_EP["cold"] += float(cold)


def pf2b_episode_cold_line(episode: int = 0) -> str:
    """The PF2b episode's decode cost of the held cascade (called at the episode end; resets the episode sums): rounds during the episode,
    cold lookups per round during it, the baseline per round (rounds without a hold, the last ones of this boot), the extra per round."""
    n, c = PF2B_EP["rounds"], PF2B_EP["cold"]
    base = (sum(FREE_COLD) / len(FREE_COLD)) if FREE_COLD else 0.0
    during = c / n if n else 0.0
    extra = (during - base) if n else 0.0
    PF2B_TOT["episodes"] += 1.0
    PF2B_TOT["rounds"] += n
    PF2B_TOT["cold"] += c
    PF2B_TOT["extra_sum"] += extra * n
    PF2B_EP["rounds"], PF2B_EP["cold"] = 0.0, 0.0
    return (f"FORMHP-PF2B-HELDCOLD episode={episode} decode_rounds={int(n)} cold_per_round={during:.1f} baseline_per_round={base:.1f} "
            f"(n={len(FREE_COLD)}) extra_per_round={extra:+.1f} boot_rounds={int(PF2B_TOT['rounds'])} "
            f"boot_extra_per_round={(PF2B_TOT['extra_sum'] / PF2B_TOT['rounds']) if PF2B_TOT['rounds'] else 0.0:+.1f}")


def summary() -> str:
    """Boot totals for the CHUNK-ROOM line."""
    s = STATS
    return (f"lendack {'on' if on() else 'off'} refused={s['refused']} (COMMIT {s['refused_COMMIT']} PREPARE {s['refused_PREPARE']} "
            f"LAND {s['refused_LAND']}) age_ms p50={_pct(AGES_MS, 0.5):.0f} max={max(AGES_MS) if AGES_MS else 0.0:.0f} "
            f"want={s['want_set']} (handback {s.get('want_handback', 0)}, refused {s.get('refused_handback', 0)}) next={s['cleared_next']} "
            f"chain_end={s.get('cleared_chain_end', 0)} held_ms p50={_pct(HELD_MS, 0.5):.0f} expired={s['expired']} "
            f"expired_ms max={max(EXPIRED_MS) if EXPIRED_MS else 0.0:.0f} granted={s['granted']} "
            f"grant_ms p50={_pct(GRANT_MS, 0.5):.0f} deferred job/prepare/land/commit={s['defer_job']}/{s['defer_prepare']}/"
            f"{s['defer_land']}/{s['defer_commit']} prepare_waits={s['prep_waits']} hits={s['prep_hits']} "
            f"looks_beside_decode={s.get('prep_looks_decode', 0)} hits={s.get('prep_look_hits', 0)} want_repeat={s.get('want_repeat', 0)} "
            f"held_rounds={s.get('held_rounds', 0)} held_cold p50={_pct(HELD_COLD, 0.5):.0f} max={max(HELD_COLD) if HELD_COLD else 0.0:.0f} "
            f"wait_ms p50={_pct(PREP_WAIT_MS, 0.5):.1f} pf2b_held_rounds={int(PF2B_TOT['rounds'])} "
            f"pf2b_extra_cold_per_round={(PF2B_TOT['extra_sum'] / PF2B_TOT['rounds']) if PF2B_TOT['rounds'] else 0.0:+.1f} "
            f"episodes_lapsed={int(s.get('episodes_lapsed', 0))}")


def reset_for_tests() -> None:
    for k in STATS:
        STATS[k] = 0
    AGES_MS.clear()
    GRANT_MS.clear()
    PREP_WAIT_MS.clear()
    HELD_MS.clear()
    HELD_COLD.clear()
    FREE_COLD.clear()
    PF2B_EP.update(rounds=0.0, cold=0.0)
    PF2B_TOT.update(episodes=0.0, rounds=0.0, cold=0.0, extra_sum=0.0)
    EXPIRED_MS.clear()
    EP["t0"], EP["n"], EP["t_last"] = None, 0, None
