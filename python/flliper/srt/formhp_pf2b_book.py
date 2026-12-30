"""formhp-pf2b-runner-1108 S1j: a stage episode's VRAM -- booked ONLY through the card's household (formhp_vram_haus, the decision 08.11.:
one decider per card; this module books nothing itself, holds nothing, prices nothing beside it).

EVENTS (never a clock, never in the decode path, never blocking -- the household answers O(1) from its mirror):
  begin   one ``Ask(consumer="pf2b-stage", need, min=need)`` per STAGE card (all or nothing: a stage without its range's weights + mirror
          cannot run, so the minimum is the whole need); the 5090's part (rows for the moved experts + its hand-off inboxes + the KV / state
          landing) is NOT a second pass_start on the 5090 (that would replace the chunk room's pass need): it is an EXTRA the chunk room's own
          ask adds (``host_extra_bytes``, formhp_chunk_fit._haus_need_bytes) for as long as the episode runs;
          a card without a household (S1 arms the 5090 only) or a refused grant -> the episode does not start (today's path), every grant
          already taken goes back at once;
  end     every stage card's ``pass_end(next_admitted=False)`` (the room returns), the host extra drops to 0.
The cascade hold (formhp_lendack consumer "pf2b") rides on the same two events.

What a stage card needs (MiB, formhp_pf2b_stages.vram's terms): dense weights of its range + transients + mirror (episode cells, the cached
prefix's cells -- V1 KV_IN --, indexer keys, GDN state) + exchange areas + hand-off inboxes. The household answers with the room it lends
(slots per layer = the swap's size, formhp_pf2b_xfer) and where the victims go (partner = the 5090's free rows).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

CONSUMER = "pf2b-stage"
MARK = "FORMHP-PF2B-COVER"
MIB = 1 << 20

#: the running episode's extra MiB on the 5090 (read by the chunk room's ask; 0 outside an episode) -- one float, no lock
_HOST_EXTRA = {"mib": 0.0}
#: what a refusing household said a card could give (Grant.covered_mib, up to its plan line) -- the NEXT episode's cut takes it as that card's
#: upper limit (formhp_pf2b_stages.plan cap_mib); a granted card clears it.
#: pf2bfix-1110 (C): it holds ONLY while the cause that made it stands. 7xc3: 3080a refused once
#: (covers 133 MiB) and the cap of 133 MiB then went into EVERY later plan ("vram / rules: no cut fits" -> pf2a), while nothing booked again that
#: could clear it. Now the cap is stored with the household's reading of that moment (``_COVER_FP``: capacity = free above the plan line + the pool's
#: free, room ceiling, lend_ok) and :func:`cover_caps` -- called at every planning event -- re-measures the account (free by NVML for a 3080, an event,
#: no clock) and DROPS the cap when the reading moved: more than ``COVER_TOL_MIB`` of capacity, another room ceiling or lend state. The cause is
#: re-evaluated at the household's next event; while it stands (the same reading) the cap stands, and the plan line names it.
_COVER: Dict[int, float] = {}
#: card -> (capacity MiB, room ceiling MiB, lend_ok, fresh) of the household reading the cap was made from; _COVER_NEED = the refused need (MiB)
_COVER_FP: Dict[int, Tuple[float, float, bool, bool]] = {}
_COVER_NEED: Dict[int, float] = {}
#: pf2bfix2-1110 (N1): the cap is dropped only when the NEW reading could cover the refused need (``_could_cover``), or when the refusal's reading was not fresh
#: and this one is; the change of the reading alone (NVML moves tens of MiB on a working 3080) no longer ends it. COVER_TOL_MIB is the movement below which a
#: not-covering reading is the same cause (kept as is, no line).
COVER_TOL_MIB = 64.0
#: FEATURE-EFFECT pf2b-cover: how often a cap was set / kept (a re-measurement that did not cover) / dropped / cleared by a grant -- the alternation (cap, drop,
#: stage, refusal, cap ...) of a household that moves at every event shows here
_COVER_STATS: Dict[str, int] = {"set": 0, "kept": 0, "dropped": 0, "cleared": 0}
FE_NAME = "pf2b-cover"


def _cover_effect() -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "cap_set", 0.0, None, cost="none: one reading per planning event", lower_is_better=True,
                    physics_src="the household's last refusal (Grant.covered_mib), re-measured at the next planning event")
        fe.observe(FE_NAME, float(_COVER_STATS["set"]))
        for k in ("kept", "dropped", "cleared"):
            fe.observe(FE_NAME, float(_COVER_STATS[k]), key=k)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fp_of(h: Any) -> Optional[Tuple[float, float, bool, bool]]:
    """The household reading a cap was made from: (capacity = free above the plan line + the pool's free, room ceiling, lend_ok, fresh), MiB; None for an
    account without a snapshot (a test double). ``fresh`` = the free reading was not older than the household's own limit (a stale reading counts 0 free)."""
    s = getattr(h, "snapshot", None)
    if s is None:
        return None
    try:
        from flliper.srt import formhp_vram_haus as _vh

        clock = getattr(h, "clock", None)
        fresh = True if clock is None else (float(clock()) - float(s.free_t)) <= float(_vh.FREE_FRESH_S)
        return (max(0.0, float(s.free_above_plan())) + max(0.0, float(s.pool_free_mib)), float(s.room_ceiling_mib), bool(s.lend_ok), bool(fresh))
    except (AttributeError, TypeError, ValueError):
        return None


def _could_cover(card: int, fp: Tuple[float, float, bool, bool], need: float) -> bool:
    """Could a household in this reading cover ``need``? capacity + what it may lend (the room ceiling, only with a lend path; the host card has no ceiling
    to read here: with a lend path it counts as able, the booking decides). Optimistic on purpose: a cap dropped wrongly costs one refused booking, a cap kept
    wrongly costs the episode."""
    cap, ceil, lend_ok, _fresh = fp
    lend = 0.0
    if lend_ok:
        lend = float("inf") if int(card) == 0 else max(0.0, ceil)
    return cap + lend + 1e-6 >= float(need)


def _cover_note(card: int, g: Any, h: Any, need: float = 0.0) -> None:
    """A booking attempt's grant for ``card``: clear / store its cap, and say so (effect line FORMHP-PF2B-COVER, FEATURE-EFFECT pf2b-cover)."""
    card = int(card)
    if getattr(g, "ok", False):
        _COVER_FP.pop(card, None)
        _COVER_NEED.pop(card, None)
        if _COVER.pop(card, None) is not None:
            _COVER_STATS["cleared"] += 1
            logger.info("%s card=%d cap cleared: the household granted", MARK, card)
            _cover_effect()
        return
    cov = getattr(g, "covered_mib", None)
    if cov is None:
        return
    _COVER[card] = max(0.0, float(cov))
    _COVER_NEED[card] = float(need)
    fp = _fp_of(h)
    if fp is None:
        _COVER_FP.pop(card, None)
    else:
        _COVER_FP[card] = fp
    _COVER_STATS["set"] += 1
    logger.info("%s card=%d cap %.0f MiB stored (what the household could give; refused need %.0f MiB): %s -- stands until a planning event reads a household that could "
                "cover the need (%s)", MARK, card, _COVER[card], float(need), str(getattr(g, "reason", ""))[:200],
                "not re-measurable: stands until a booking clears it" if fp is None else
                f"capacity {fp[0]:.0f} MiB, ceiling {fp[1]:.0f} MiB, lend_ok {int(fp[2])}, fresh {int(fp[3])}")
    _cover_effect()


def _cover_revalidate(haus_get: Optional[Callable[[int], Any]] = None) -> None:
    """The next planning event (``cover_caps``): every stored cap with a known reading is re-measured now (the account's own refresh: NVML for a 3080). It is
    dropped when the new reading COULD cover the refused need, when the refusal's reading was stale and this one is fresh, or when the account cannot be read;
    a reading that moved but still cannot cover keeps the cap (the cause stands)."""
    if not _COVER_FP:
        return
    get = haus_get if haus_get is not None else _haus_get()
    for card in sorted(_COVER_FP):
        old = _COVER_FP[card]
        need = float(_COVER_NEED.get(card, 0.0))
        err = "no household account"
        try:
            h = get(card)
        except Exception as exc:  # noqa: BLE001 -- no fresh reading: a cap cannot stand on a cause nobody measured
            h, err = None, f"{type(exc).__name__}: {exc}"
        cur = _fp_of(h) if h is not None else None
        if cur is None:
            why = f"cannot re-measure ({err})"
        elif cur[3] and not old[3]:
            why = "the refusal was made on a STALE free reading (counted 0), this one is fresh"
        elif _could_cover(card, cur, need):
            why = (f"the new reading could cover the refused need {need:.0f} MiB (capacity {cur[0]:.0f} + lend "
                   f"{'any' if (int(card) == 0 and cur[2]) else f'{cur[1]:.0f}' if cur[2] else '0'} MiB; was capacity {old[0]:.0f}, ceiling {old[1]:.0f}, lend_ok {int(old[2])})")
        else:
            if abs(cur[0] - old[0]) > COVER_TOL_MIB or cur[1] != old[1] or cur[2] != old[2]:
                _COVER_FP[card] = cur
                _COVER_STATS["kept"] += 1
                logger.info("%s card=%d cap %.0f MiB KEPT at this planning event: the reading moved (capacity %.0f->%.0f, ceiling %.0f->%.0f MiB, lend_ok %d->%d) but "
                            "cannot cover the refused need %.0f MiB", MARK, card, _COVER.get(card, 0.0), old[0], cur[0], old[1], cur[1], int(old[2]), int(cur[2]), need)
                _cover_effect()
            continue
        cap = _COVER.pop(card, None)
        _COVER_FP.pop(card, None)
        _COVER_NEED.pop(card, None)
        _COVER_STATS["dropped"] += 1
        logger.info("%s card=%d cap %s dropped at this planning event: %s -- the plan is cut afresh, the household decides at the booking", MARK, card,
                    "-" if cap is None else f"{cap:.0f} MiB", why)
        _cover_effect()


def event_readings() -> Dict[int, Any]:
    """formhp-v100vramask-1110: THE planning event's V100 reading -- one NVML ask per registered V100, made now on the caller's thread (the gate worker, ``formhp_pf2b_gate._plan_into``).
    Everything after it -- ``cover_caps``, the planner's ``rates()``, the booking (``begin`` on the scheduler thread), the episode price, the ledger tick -- reads the household's copy
    of that reading (value, age) and asks nobody. -> {card: formhp_vram_haus.V100Reading(free, src, t_ns, mono_ns) | None}. Never raises."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        return _vh.v100_event_ask()
    except Exception as exc:  # noqa: BLE001 -- the household's old figures / board word stand
        logger.warning("%s V100 event reading failed (%s: %s): the households keep the board word", MARK, type(exc).__name__, exc)
        return {}


def cover_caps(names: Optional[Mapping[int, str]] = None, haus_get: Optional[Callable[[int], Any]] = None) -> Dict[str, float]:
    """card name -> MiB cap for the planner (from the last refusals that still stand: :func:`_cover_revalidate` first)."""
    _cover_revalidate(haus_get)
    if names is None:
        from flliper.srt.formhp_pf2b_program import RANKS

        names = {int(r): c for c, r in RANKS.items()}
    return {names[c]: float(m) for c, m in _COVER.items() if c in names}


def offers(names: Optional[Mapping[int, str]] = None, haus_get: Optional[Callable[[int], Any]] = None) -> Dict[str, Any]:
    """pf2b5k-1110 (Ae2): card name -> :class:`formhp_pf2b_stages.Offer`, the Hauptverteiler's offer per partner card read NOW (the planning event; the same reading
    ``_fp_of`` takes for a cap: capacity above the plan line + the pool's free, the room ceiling, ``lend_ok``). The planner only READS it -- the household decides at the
    booking. A STALE free reading counts 0 free (the household's own OOM-safe direction). A card without a household account / a reading gives no entry (the planner
    then uses its seed row for it and names ``src=seed``). The 5090 (card 0) has none here: its room is :func:`host_room` ((474); was ``HOST_ROOM_MIB``). Never raises."""
    from flliper.srt.formhp_pf2b_stages import Offer

    if names is None:
        from flliper.srt.formhp_pf2b_program import RANKS

        names = {int(r): c for c, r in RANKS.items()}
    try:
        get = haus_get if haus_get is not None else _haus_get()
    except Exception:  # noqa: BLE001 -- no household: the seeds
        return {}
    out: Dict[str, Any] = {}
    for card in sorted(int(c) for c in names):
        if card == 0:
            continue
        try:
            h = get(card)
            fp = _fp_of(h) if h is not None else None
        except Exception as exc:  # noqa: BLE001 -- no reading for this card
            logger.debug("%s offers: card %d not read: %s", MARK, card, exc)
            continue
        if fp is None:
            continue
        cap, ceil, lend_ok, fresh = fp
        # int12 / review 11.11.: no warm-held add -- the V100 stage is offloaded between episodes (BootStage), its bytes are in the card's free.
        out[str(names[card])] = Offer(str(names[card]), cap if fresh else 0.0, max(0.0, ceil), bool(lend_ok), bool(fresh), "household")
    return out


@dataclasses.dataclass
class Booking:
    ok: bool
    grants: Dict[int, Any]                 # card index -> Grant
    host_extra_mib: float
    reason: str
    lend_slots: Dict[int, int] = dataclasses.field(default_factory=dict)
    to_partner: Dict[int, int] = dataclasses.field(default_factory=dict)
    #: PF2b regions per episode (formhp_pf2b_lease): the region MiB inside each stage card's ONE ask (Hauptverteiler: one pass need per account --
    #: a card with a stage AND a region is asked once with the sum)
    region_mib: Dict[int, float] = dataclasses.field(default_factory=dict)
    #: formhp-v100vramask-1110: the age (ms) of each V100's planning-event NVML reading AT THE BOOKING (no ask is made here; on the BOOK line)
    v100_age_ms: Dict[int, float] = dataclasses.field(default_factory=dict)
    v100_age_limit_ms: float = 0.0
    #: review R3 / R5: which source each V100's figure came from at the booking (nvml | word7) and the V100 stages this episode lost to an old reading ({card name: age ms})
    v100_src: Dict[int, str] = dataclasses.field(default_factory=dict)
    v100_dropped: Dict[str, float] = dataclasses.field(default_factory=dict)


#: formhp-v100vramask-1110 (review P3): the planning event's V100 reading may be this old when the booking uses it (the gate worker measured it at the start of ``_plan_into``; the plan
#: itself takes 200-400 ms, so the limit is the larger of this and ``V100_READING_PLAN_FACTOR`` x the episode's plan_ms; the gate also asks a SECOND time at the end of the planning, so
#: at the booking the reading is normally milliseconds old). Older = ONLY the V100 STAGE of this episode drops out, NAMED: the executor (formhp_pf2b_exec, phase plan) swaps to the plan
#: WITHOUT a V100 stage that the gate worker computed at the same event (``stale_v100_stage_cards`` -> ``formhp_pf2b_gate.use_plan_without_v100``, O(1); the V100 stay expert owners)
#: and the other stages (5090, 3080) are booked with it -- the booking itself is never cancelled for it, nothing is planned on the scheduler thread. formhp-pf2bfresh-1113: before that judgement the executor asks every V100 stage card FRESH (``fresh_v100_at_booking``, one ask, its own answer, 20 ms deadline), so the reading is normally milliseconds old however long the passes between the end of the planning and the booking took; the limit is not raised. Limit and age are on the
#: BOOK line (also when ok=1).
V100_READING_MAX_AGE_MS = 250.0
V100_READING_PLAN_FACTOR = 2.0


def v100_age_limit_ms(plan_ms: float = 0.0) -> float:
    """max(250 ms, 2 x plan_ms), capped at ``formhp_vram_haus.V100_EVENT_READING_MAX_S`` (review R3: beyond it the household itself takes board word 7, so an NVML age above that
    is not what a booking would use)."""
    from flliper.srt import formhp_vram_haus as _vh

    return min(max(V100_READING_MAX_AGE_MS, V100_READING_PLAN_FACTOR * max(0.0, float(plan_ms or 0.0))), _vh.V100_EVENT_READING_MAX_S * 1e3)


def stale_v100_stage_cards(stages: Any, limit_ms: float) -> Dict[str, float]:
    """The V100 cards that hold a STAGE of ``stages`` (a plan's stage list) whose planning-event reading is older than ``limit_ms`` now -> {card name: age ms}. A card with no event
    reading (the ask failed: board word 7 within its heartbeat age) is not stale by this rule. Never asks, O(stages)."""
    out: Dict[str, float] = {}
    try:
        from flliper.srt import formhp_vram_haus as _vh
        from flliper.srt.formhp_pf2b_program import RANKS

        for st in stages or ():
            c = str(getattr(st, "card", ""))
            if int(getattr(st, "layers", 0) or 0) <= 0 or c in out or c not in RANKS or int(RANKS[c]) not in _vh.v100_cards():
                continue
            a = _vh.v100_reading_age_ms(int(RANKS[c]))
            if a is not None and a > float(limit_ms):
                out[c] = round(a, 1)
    except Exception:  # noqa: BLE001 -- no verdict: the booking goes on with what the household has
        return {}
    return out


FRESH_MARK = "FORMHP-PF2B-FRESH"


def fresh_booking_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK`` (default ON; 0 = the booking takes the planning event's reading as before, the age limit only)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK.get())
    except Exception:  # noqa: BLE001
        import os

        return str(os.environ.get("FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK", "1")).strip().lower() not in ("0", "false", "off", "no")


def fresh_v100_at_booking(stages: Any, episode: int = 0) -> Dict[str, str]:
    """formhp-pf2bfresh-1113 (E4 7e0ea0eb40: episodes 3 / 4 REFUSED, "V100 reading too old" 21.5 s / 4.2 s): the booking is a planning event that books VRAM, so
    it takes a FRESH reading of every V100 that holds a stage of ``stages`` -- one ask SENT NOW, THIS ask's answer awaited within the client's deadline (``formhp_peer_vramask.BOOKING_DEADLINE_S``,
    20 ms; a peer answers in 0.15 ms p90) -- instead of the age-limited reading of the gate worker's planning event, which is as old as the prefill passes between the end of the planning and the
    booking (PFPAUSE queue_ms=17197). The age limit (``v100_age_limit_ms``) is NOT raised: after a fresh answer the reading is milliseconds old, the limit check stays as the net. Every card
    gets one line: answered (ms waited, age on arrival) or FAILED (which peer, how long waited, why) -- a failed ask is never a silent go-on: the card is returned here and the executor drops its
    V100 stage like an old reading (or refuses by name when there is no plan without one). -> ``{card name: reason}`` of the cards whose fresh ask failed; ``{}`` = all answered / nothing to ask /
    switch off. Never raises (an error of this function is a named warning and no verdict, the age limit still applies)."""
    out: Dict[str, str] = {}
    if not fresh_booking_on():
        return out
    try:
        from flliper.srt import formhp_peer_vramask as _nv
        from flliper.srt import formhp_vram_haus as _vh
        from flliper.srt.formhp_pf2b_program import RANKS

        cards: Dict[int, str] = {}
        for st in stages or ():
            c = str(getattr(st, "card", ""))
            if int(getattr(st, "layers", 0) or 0) <= 0 or c not in RANKS or int(RANKS[c]) not in _vh.v100_cards():
                continue
            cards[int(RANKS[c])] = c
        if not cards:
            return out
        for rank, ba in sorted(_vh.v100_booking_ask(sorted(cards)).items()):
            name = cards[rank]
            if ba.ok:
                logger.info("%s episode=%d card=%s peer=%s%s: the booking's own ask was answered in %.2f ms (reading %.2f ms old on arrival): the booking decides on this figure", FRESH_MARK,
                            int(episode), name, ba.bdf, f" ({ba.label})" if ba.label else "", ba.ms, float(ba.age_ms or 0.0))
            else:
                out[name] = ba.why
                logger.warning("%s episode=%d card=%s peer=%s%s: the booking's own ask FAILED after %.1f ms (deadline %.0f ms): %s -- no fresh V100 reading, the V100 stage of this "
                               "episode is not booked on an old one", FRESH_MARK, int(episode), name, ba.bdf, f" ({ba.label})" if ba.label else "", ba.ms, _nv.BOOKING_DEADLINE_S * 1e3, ba.why)
    except Exception as exc:  # noqa: BLE001 -- named; the age limit still stands
        logger.warning("%s episode=%d the booking's fresh V100 ask raised %s: %s -- no verdict from it, the age limit still applies", FRESH_MARK, int(episode), type(exc).__name__, exc)
        return {}
    return out


def host_room(haus_get: Optional[Callable[[int], Any]] = None) -> Optional[float]:
    """formhp-pf2b-hostroom-1202 (474): the host card's room ceiling as its household measured it (``snapshot.room_ceiling_mib``: the lend rule of ITS
    boot arena, formhp_chunk_fit.room_ceiling_bytes), MiB -- what the planner's host budget starts from instead of a fixed number. None = no household,
    no account of card 0, or no reading yet (the planner then takes the boot plan's figure). The planner only READS it. Never raises."""
    try:
        get = haus_get if haus_get is not None else _haus_get()
        h = get(0)
        v = float(h.snapshot.room_ceiling_mib)
        return v if v > 0.0 else None
    except Exception:  # noqa: BLE001 -- no household / no snapshot
        return None


def _haus_get() -> Callable[[int], Any]:
    from flliper.srt import formhp_vram_haus as _vh

    if not _vh.enabled():
        return lambda _c: None
    return _vh.get


def _vh_account(card: int) -> Any:
    """The card's household account as it stands (no re-measurement: the refusal's own reading), None without one."""
    from flliper.srt import formhp_vram_haus as _vh

    return _vh._CARDS.get(int(card))


def _joint_booking(stage_need_mib: Mapping[int, float], rows: int, get: Callable[[int], Any],
                   posten: Optional[Mapping[int, Mapping[str, float]]] = None) -> Optional[Any]:
    """formhp-vramboss-1109 S2: the joint booking of the Hauptverteiler when it is on and every stage card has a real household account; None = the
    per-card loop below (switch off, a card without an account -- its refusal reason stays the loop's)."""
    from flliper.srt import formhp_vram_haus as _vh

    if not _vh.enabled() or not _vh.boss_on():
        return None
    asks = {}
    for card in sorted(int(c) for c in stage_need_mib):
        h = get(card)
        if not isinstance(h, _vh.Haushalt):
            return None
        need = float(stage_need_mib[card])
        split = tuple(sorted((str(k), float(v)) for k, v in dict((posten or {}).get(card, {})).items() if float(v) > 0.0))
        asks[card] = (h, _vh.Ask(CONSUMER, need, min_mib=need, need_src="priced", rows=int(rows), may_lend=True, posten=split))
    if not asks:
        return None
    return _vh.BOSS.book_episode(asks)


#: review-pf2b-epreg-1109 B3: how often the chunk room READ the extra for a household ask (formhp_chunk_fit._haus_need_bytes) -- the host's
#: episode region (formhp_pf2b_lease: an extra of the running episode) is opened only after a read that carried it
_EXTRA_READS = {"n": 0}


def host_extra_bytes() -> int:
    """The running episode's extra demand on the 5090 (0 outside one) -- added by the chunk room to its own pass need (every call is an ask's
    read: counted, :func:`extra_reads`)."""
    _EXTRA_READS["n"] = int(_EXTRA_READS["n"]) + 1
    return int(float(_HOST_EXTRA["mib"]) * MIB)       # a KEPT region is NOT added: it is already missing in the measured free (end2-v3: counted once)


def kept_host_mib() -> float:
    """A VIEW on the Hauptverteiler's named kept item(s) of the 5090 (end2-v3: there is no ledger of its own)."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        return float(_vh.BOSS.kept_mib(0))
    except Exception:  # noqa: BLE001
        return 0.0


def host_extra_mib() -> float:
    """The extra now (MiB) -- a plain read, NOT counted as an ask's read (:func:`host_extra_bytes` is)."""
    return float(_HOST_EXTRA["mib"])


def extra_reads() -> int:
    """How many household asks of the chunk room have read the extra so far (monotonic)."""
    return int(_EXTRA_READS["n"])


#: formhp-pf2b-end2-1109 A12.8 B3 (the grant behind the read): the chunk room's household ask that CARRIED the extra -- ``gen`` counts the asks,
#: ``covered`` = the grant covered the need (ok, no wait, covered_mib >= need). The host's episode region opens only after a covered ask.
_EXTRA_GRANT: Dict[str, Any] = {"gen": 0, "covered": False, "covered_mib": 0.0, "need_mib": 0.0, "wait": ""}


def note_extra_grant(need_mib: float, grant: Any) -> None:
    """formhp_chunk_fit, right after each ``_haus_ask`` while the extra is > 0: the ask's grant. O(1)."""
    wait = ""
    try:
        wait = str(getattr(grant, "wait", "") or "")
        ok = bool(getattr(grant, "ok", False)) and not wait
        cov = getattr(grant, "covered_mib", None)
        cov = float(need_mib) if cov is None and ok else float(cov or 0.0)
        covered = bool(ok and cov + 1e-6 >= float(need_mib))
    except Exception:  # noqa: BLE001 -- an unreadable grant is "not covered" (the region stays closed)
        covered, cov = False, 0.0
    _EXTRA_GRANT.update(gen=int(_EXTRA_GRANT["gen"]) + 1, covered=covered, covered_mib=float(cov), need_mib=float(need_mib), wait=wait[:80])


def extra_grant_gen() -> int:
    return int(_EXTRA_GRANT["gen"])


def extra_granted(after_gen: int) -> Optional[bool]:
    """None while no ask carrying the extra came after ``after_gen``; else whether the LAST such ask covered its need."""
    if int(_EXTRA_GRANT["gen"]) <= int(after_gen):
        return None
    return bool(_EXTRA_GRANT["covered"])


def extra_grant_info() -> Tuple[float, float]:
    """(covered_mib, need_mib) of the last ask that carried the extra (for the refusal text)."""
    return float(_EXTRA_GRANT["covered_mib"]), float(_EXTRA_GRANT["need_mib"])


def extra_grant_wait() -> str:
    """formhp-pf2b-lendopen-bound-1201 (446): what the last ask that carried the extra WAITS for ("" = nothing: it was refused or too small). A
    grant that names a wait is not a covered one -- Z1E72: 148 asks "grant room 4700->9216 (+4516) warte=victims-moved max
    2157 ms", read as "covered 7672 < need 7672 MiB"."""
    return str(_EXTRA_GRANT.get("wait") or "")


def add_host_extra(mib: float) -> float:
    """formhp_pf2b_lease (the 5090's episode region): +/- MiB on the running episode's extra (never below 0) -> the extra now."""
    _HOST_EXTRA["mib"] = max(0.0, float(_HOST_EXTRA["mib"]) + float(mib))
    return float(_HOST_EXTRA["mib"])


def begin(stage_need_mib: Mapping[int, float], host_extra_mib: float, *, rows: int, haus_get: Optional[Callable[[int], Any]] = None,
          cascade: Any = None, episode_s: float = 60.0, region_mib: Optional[Mapping[int, float]] = None,
          posten: Optional[Mapping[int, Mapping[str, float]]] = None,
          v100_age_limit_ms: Optional[float] = None, v100_dropped: Optional[Mapping[str, float]] = None) -> Booking:
    """Book a stage episode: one ask per stage card (card index -> MiB), all or nothing. ``cascade`` = the swap driver whose records the
    episode holds back (formhp_lendack consumer "pf2b"), None = no cascade. ``region_mib`` = the share of each card's need that is its episode
    region (already INSIDE ``stage_need_mib``: one ask per card with the sum; recorded on the booking for formhp_pf2b_lease). ``posten`` = per card
    the split of that ONE ask ({pf2b_regionen, pf2b_stufe, pf2b_graph}: formhp_vram_haus.STAGE_POSTEN; S5a, the same for a 3080 and a V100) -- a label
    the Hauptverteiler books with the ask and drops at the episode's end; the decision is made on the sum."""
    get = haus_get if haus_get is not None else _haus_get()
    from flliper.srt import formhp_vram_haus as _vh

    # formhp-v100vramask-1110: the V100 free figure is the planning event's reading (gate worker); nobody is asked here. Its age and the limit go on the BOOK line. A reading older than
    # the limit does not cancel this booking: the executor takes the V100 STAGE out of the plan BEFORE it books (stale_v100_stage_cards -> re-plan without it), so what is booked is
    # the plan's other stages
    lim = float(V100_READING_MAX_AGE_MS if v100_age_limit_ms is None else v100_age_limit_ms)
    ages: Dict[int, float] = {}
    srcs: Dict[int, str] = {}
    dropped = {str(c): float(a) for c, a in dict(v100_dropped or {}).items()}
    for _c in sorted(int(c) for c in stage_need_mib):
        _a = _vh.v100_reading_age_ms(_c) if _c in _vh.v100_cards() else None
        if _a is not None:
            ages[_c] = round(_a, 1)
            srcs[_c] = str(_vh.v100_reading_source(_c))

    grants: Dict[int, Any] = {}
    taken: List[Any] = []
    why = ""
    # D4 (review to fd63c0814f): the HOST's extra is checked in the SAME decision of the Hauptverteiler -- but DRY only. Card 0 goes
    # through the boss's Phase-1 computation (pass_start(..., dry=True): the grant is decided, nothing is booked, no line) BEFORE the stage
    # cards are booked, so a refusing 5090 costs the episode nothing that would have to be unwound, and a granting one does not double-book:
    # the extra itself is carried afterwards by the ONE existing route (_HOST_EXTRA + formhp_pf2b_lease), exactly as before fd63c0814f.
    hx = max(0.0, float(host_extra_mib))
    h0 = get(0) if hx > 0.0 else None
    if h0 is not None:
        ask0 = _vh.Ask(CONSUMER, hx, min_mib=hx, need_src="priced", rows=int(rows), may_lend=True, inside_room=True)   # pf5l3f-1114: the extra of the episode that IS the prefill lives inside the room in use
        if isinstance(h0, _vh.Haushalt):
            # Review F4 (12.11.): a REAL household answers ONLY through the dry phase. An exception there is a named refusal of the episode -- never a fall back to
            # ``h0.pass_start`` (that books card 0 for real, and the extra is carried by _HOST_EXTRA below: counted twice).
            try:
                g0 = _vh.BOSS.pass_start(h0, ask0, dry=True)         # the dry phase of the SAME joint decision (no booking, no line)
            except Exception as exc:  # noqa: BLE001
                why = f"card 0: the household's dry decision failed ({type(exc).__name__}: {str(exc)[:80]})"
                g0 = None
        else:
            # a stand-in household (tests): its own pass_start decides; the booking it made is returned AT ONCE, so the dry answer leaves nothing behind either
            g0 = h0.pass_start(ask0)
            if g0.ok:
                try:
                    h0.pass_end(False, why="pf2b dry host decision")
                except Exception:  # noqa: BLE001
                    pass
        if g0 is not None and not g0.ok:
            why = f"card 0: household refused {hx:.0f} MiB ({getattr(g0, 'reason', '')})"
        elif g0 is not None and g0.ok and "carried INSIDE the room in use" in str(getattr(g0, "reason", "")):
            logger.info("%s PF2b extra %.0f MiB carried INSIDE the room in use (%s)", MARK, hx, str(getattr(g0, "reason", ""))[:240])   # pf5l3g-1114 (review): the success is named too
    if why:
        return Booking(False, {}, hx, why, v100_age_ms=ages, v100_age_limit_ms=lim, v100_src=srcs, v100_dropped=dropped)
    joint = _joint_booking(dict(stage_need_mib), rows, get, posten)   # Phase 2 books the STAGE cards only -- card 0 already decided dry above
    if joint is not None:
        # formhp-vramboss-1109 S2: every stage card in ONE decision of the Hauptverteiler (all or nothing, nothing booked / returned on a refusal)
        ok, grants, why = joint
        for card, g in grants.items():
            _cover_note(card, g, _vh_account(card), float(dict(stage_need_mib).get(card, 0.0)))
        if not ok:
            return Booking(False, {}, 0.0, why, v100_age_ms=ages, v100_age_limit_ms=lim, v100_src=srcs, v100_dropped=dropped)
    for card in ([] if joint is not None else sorted(int(c) for c in stage_need_mib)):
        need = float(stage_need_mib[card])
        h = get(card)
        if h is None:
            why = f"card {card}: no VRAM household (S1 arms the 5090 only; booking only through the household)"
            break
        split = tuple(sorted((str(k), float(v)) for k, v in dict((posten or {}).get(card, {})).items() if float(v) > 0.0))
        g = h.pass_start(_vh.Ask(CONSUMER, need, min_mib=need, need_src="priced", rows=int(rows), may_lend=True, posten=split))
        taken.append(h)
        grants[card] = g
        _cover_note(card, g, h, need)
        if not g.ok:
            why = f"card {card}: household refused {need:.0f} MiB ({g.reason})"
            break
    if why:
        for h in taken:
            h.pass_end(False, why="pf2b episode not started")
        return Booking(False, {}, 0.0, why, v100_age_ms=ages, v100_age_limit_ms=lim, v100_src=srcs, v100_dropped=dropped)
    _HOST_EXTRA["mib"] = max(0.0, float(host_extra_mib))
    if cascade is not None:
        from flliper.srt import formhp_lendack as _la

        # the hold lasts the episode (its end is the event); the net = twice the priced duration
        _la.want(cascade, who="pf2b", bound=2.0 * max(1.0, float(episode_s)))
    return Booking(True, grants, float(host_extra_mib), "granted",
                   lend_slots={c: int(g.lend_slots) for c, g in grants.items()},
                   to_partner={c: int(g.to_partner) for c, g in grants.items()},
                   region_mib={int(c): float(m) for c, m in dict(region_mib or {}).items() if int(c) in grants}, v100_age_ms=ages, v100_age_limit_ms=lim, v100_src=srcs, v100_dropped=dropped)


def end(booking: Booking, *, haus_get: Optional[Callable[[int], Any]] = None, cascade: Any = None, part: str = "all") -> None:
    """The episode ended (its last pass, an abort, a request end): every stage card's room returns, the host extra drops, the cascade runs.

    formhp-pf2b-end2-1109 A12.12: ``part`` splits the end of a two-phase END -- ``"hold"`` = only the cascade lock (lendack "pf2b") and its line
    (at the END's send: the lock goes with the record); ``"haus"`` = the host extra to 0 and the cards' accounts (C3, after every region was freed
    physically); ``"all"`` (default) = both, as before."""
    if part not in ("all", "hold", "haus"):
        raise ValueError(f"formhp_pf2b_book.end: part {part!r}")
    if part != "hold":
        _HOST_EXTRA["mib"] = 0.0
    if cascade is not None and part != "haus":
        from flliper.srt import formhp_lendack as _la

        _la.next_decision(cascade, who="pf2b")
        try:   # the decode cost of the held cascade during this episode: one line at the end (an event), the boot line in the summary
            import logging

            logging.getLogger(__name__).info(_la.pf2b_episode_cold_line(int(getattr(booking, "episode", 0))))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    if part == "hold" or not booking.ok:
        return
    get = haus_get if haus_get is not None else _haus_get()
    from flliper.srt import formhp_vram_haus as _vh

    accs = {int(card): get(card) for card in booking.grants}
    if _vh.enabled() and _vh.boss_on() and accs and all(isinstance(h, _vh.Haushalt) for h in accs.values()):
        # formhp-vramboss-1109 S3: every stage card's room back in ONE decision of the Hauptverteiler (one line, every card before / after)
        _vh.BOSS.episode_end("pf2b episode end", accounts=accs)
        return
    for card, h in accs.items():
        if h is not None:
            h.pass_end(False, why="pf2b episode end")


def book_line(b: Booking, *, episode: int = 0) -> str:
    return (f"FORMHP-PF2B-BOOK episode={episode} ok={int(b.ok)} host_extra_mib={b.host_extra_mib:.0f} "
            f"lend_slots={b.lend_slots} to_partner={b.to_partner} v100_free_age_ms={b.v100_age_ms or '-'} v100_free_src={b.v100_src or '-'} v100_age_limit_ms={f'{b.v100_age_limit_ms:.0f}' if b.v100_age_ms else '-'} v100_dropped={b.v100_dropped or '-'} reason={b.reason}")
