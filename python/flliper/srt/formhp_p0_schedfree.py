"""P0-SCHEDFREE (03.11.): live lines of the three functions that free the scheduler thread of the futile publish loop.

Boot A: ``publish_unbacked_sweep`` from KV-DOWN, once a second, 830-970 ms per sweep (128 claims refused, refused_by=
arena_claim:128,parent_unbacked:6529, every refusal a walk to the root for an R12 ledger nobody drains), the effective decode round
31 -> 211 ms. The three functions and their lines (``ON`` = once per state change WITH its inputs, ``BLOCKED`` = why a function did
not act, ``FEATURE-EFFECT`` = the window's measurement against the hypothesis):

* F1 ``ArenaMHAHostPool.claim_would_refuse`` counts as room only unreferenced COMPLETE pages WITH their L3 copy (the claim's own
  rule since S109d). ``FEATURE-EFFECT name=p0-room``: ``wrong_share`` = the share of questions answered "room" whose claim the
  arena then refused (target 0; the over-estimate of the old rule was 1.0 in boot A), ``q_true`` / ``q_false`` / ``q_false_ok`` /
  ``q_false_refused`` / ``uncopied`` (pages the room question took off). The "refused" answers are not claimed -- by design -- so
  their correctness is audited only by the next sweep's first real claim of the same top (``first_claim_refused`` / ``_ok``).
* F2 SWEEPCENSUS-1023 (port of htsglang c4b0eb1f88): one room census per sweep, a refused top answers for its chain.
  ``FEATURE-EFFECT name=p0-sweep``: metric = the sweep's ms (target 10, hypothesis 5-10 ms against 830-970 ms), ``attempts`` (write_backup
  calls = claims at the tops), ``unbacked``, ``skipped`` (arena_full_skipped), ``room_censuses``, ``room_memo_hits``.
* F-R12 the Form A host-shadow writes of the detached solo host are skipped (``form_a_host_shadow.solo_no_ledger``).
  ``FEATURE-EFFECT name=p0-r12``: metric = the shadow ledger's length at the end of a sweep on the solo host (target 0; HARM when it grows
  with the gate on), ``skipped_state`` / ``skipped_push`` (writes spared), ``dropped_cap`` (events the bound cut, only with the gate off).

Instruments only: nothing here changes a decision.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

ROOM = "p0-room"
SWEEP = "p0-sweep"
R12 = "p0-r12"
#: hypotheses (R2: planning-time target per component; the sweep is the largest single scheduler-thread item of boot A)
SWEEP_TARGET_MS = 10.0
_SAID: Dict[str, Any] = {}


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if ROOM not in fe._FEATURES:
            fe.register(ROOM, "wrong_share", 0.0, None, cost="one_census_per_sweep_generation", lower_is_better=True,
                        physics_src="none(a_count:_room_answers_the_claim_refused)", verdict_fn=_room_verdict)
            fe.register(SWEEP, "sweep_ms", SWEEP_TARGET_MS, None, cost="one_claim_per_top_one_census_per_sweep", lower_is_better=True,
                        physics_src="unknown(no_measured_floor_of_the_walk)", verdict_fn=_sweep_verdict)
            fe.register(R12, "ledger_len_on_solo", 0.0, 0.0, cost="none", lower_is_better=True,
                        physics_src="0(the_solo_host_drains_no_ledger)", verdict_fn=_r12_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _room_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    qf, wrong = int(c.get("q_false", 0)), int(c.get("q_false_refused", 0))
    extra = (f"q_true={int(c.get('q_true', 0))} q_false={qf} q_false_ok={int(c.get('q_false_ok', 0))} q_false_refused={wrong} "
             f"uncopied={int(c.get('uncopied', 0))} first_claim_ok={int(c.get('first_claim_ok', 0))} "
             f"first_claim_refused={int(c.get('first_claim_refused', 0))} (true answers are not claimed: audited by the next "
             f"sweep's first claim of the top)")
    share = wrong / qf if qf else 0.0
    aw = int(c.get("refuse_wrong", 0))
    extra += " refuse_audit=%d refuse_wrong=%d" % (int(c.get("refuse_audit", 0)), aw)
    if aw:
        return "HARM", ("%d 'refuse' answer(s) were proven wrong by the audit claim (it succeeded: the room was there, the node stayed "
                        "un-backed)" % aw), extra
    if share > 0.5:
        return "IMPL_GAP", f"{wrong} of {qf} 'room' answers were refused by the claim (the over-estimate)", extra
    return "OK", f"{wrong} of {qf} 'room' answers refused by the claim", extra


def _sweep_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    extra = (f"attempts={int(c.get('attempts', 0))} unbacked={int(c.get('unbacked', 0))} skipped={int(c.get('skipped', 0))} "
             f"room_censuses={int(c.get('room_censuses', 0))} room_memo_hits={int(c.get('room_memo_hits', 0))} "
             f"sweeps={int(f.seen.get('metric', 0))}")
    from flliper.srt import feature_effect as fe

    # B4: the metric is the FUTILE sweeps only (nothing issued: the boot A loop); the share of the wall clock all sweeps took is named
    tot_ms = float(c.get("sweep_ms_sum", 0.0))
    share = tot_ms / (win_s * 1000.0) if win_s else 0.0
    extra += " futile=%d sweep_ms_sum=%.0f wall_share=%.4f" % (int(f.seen.get("metric", 0)), tot_ms, share)
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _r12_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    extra = (f"skipped_state={int(c.get('skipped_state', 0))} skipped_push={int(c.get('skipped_push', 0))} "
             f"dropped_cap={int(c.get('dropped_cap', 0))} transit_kept={int(c.get('transit_kept', 0))} "
             f"(transit_kept = store acks whose transit rows the solo host released at once, no broadcast to defer to)")
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    if m and max(m) > 0:
        return "HARM", f"the solo host's R12 ledger holds {int(max(m))} events (nobody drains it)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _said_n(key: str, first: int = 4, every: int = 512) -> bool:
    n = _SAID[key] = _SAID.get(key, 0) + 1
    return n <= first or n % every == 0


def _on(key: str, state: Any, msg: str, *args: Any) -> None:
    """One line per change of ``state`` of ``key`` (the first call included): ON / BLOCKED lines carry their inputs."""
    if _SAID.get(key) == state:
        return
    _SAID[key] = state
    logger.info(msg, *args)


# ------------------------------------------------------------------------------------------------------------------ F1
def room_question(absent: int, free: int, referenced: int, complete: int, uncopied: Any, room: int, switch: bool,
                  answer: bool) -> None:
    """``claim_would_refuse`` took the census: its inputs and its answer (ON line on a change of the F1 state, then sampled)."""
    try:
        if not switch:
            _on("f1_state", "off", "P0-SCHEDFREE BLOCKED fn=F1 claim_would_refuse reason=switch_off "
                "(FLLIPER_PDFLIP_ROOM_SECURED_ONLY=0: every unreferenced COMPLETE page counts as room)")
            return
        if uncopied is None:
            _on("f1_state", "unreadable", "P0-SCHEDFREE BLOCKED fn=F1 claim_would_refuse reason=census_unreadable "
                "(no census / no per-slot references: the old over-estimate stands, the claim decides)")
            return
        _on("f1_state", "on", "P0-SCHEDFREE ON fn=F1 claim_would_refuse (room = free + unreferenced COMPLETE with an L3 copy) "
            "inputs: absent=%d free=%d complete=%d referenced=%d uncopied_unreferenced=%d room=%d answer=%s",
            absent, free, complete, referenced, int(uncopied), room, "refuse" if answer else "room")
        fe = _fe()
        if fe is not None:
            fe.count(ROOM, "uncopied", int(uncopied or 0))
            if _said_n("f1_line", 4, 1024):
                logger.info("P0-SCHEDFREE F1 n=%d absent=%d free=%d complete=%d referenced=%d uncopied_unreferenced=%d room=%d "
                            "answer=%s", _SAID["f1_line"], absent, free, complete, referenced, int(uncopied or 0), room,
                            "refuse" if answer else "room")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def room_answer(tree_asked: bool, said_refuse: bool, claim_ok: Any, claim_refused: bool) -> None:
    """The sweep asked the room question before a node: ``said_refuse`` (not claimed) or, after the claim, whether it was
    ``claim_ok`` / ``claim_refused`` for the arena (``arena_claim``)."""
    try:
        fe = _fe()
        if fe is None or not tree_asked:
            return
        if said_refuse:
            fe.count(ROOM, "q_true")
            return
        fe.count(ROOM, "q_false")
        if claim_ok:
            fe.count(ROOM, "q_false_ok")
        elif claim_refused:
            fe.count(ROOM, "q_false_refused")
        # the metric of the line: the share of 'room' answers the claim refused, one sample per answer
        fe.observe(ROOM, 0.0 if claim_ok else (1.0 if claim_refused else 0.0), key="metric")
    except Exception:  # noqa: BLE001
        pass


#: B2: every AUDIT_EVERY-th sweep the first "refuse" answer is checked by a REAL claim (the direction "refused although the room was
#: there" is measured by nothing else once MEMO-LITE asks the room question before every claim: ~3 ms per 32 sweeps)
AUDIT_EVERY = 32


def audit_due(tree: Any) -> bool:
    """True for every AUDIT_EVERY-th sweep of ``tree`` (a counter on the tree; the first audit is the AUDIT_EVERY-th sweep)."""
    try:
        n = int(tree.__dict__.get("_p0_audit_n", 0)) + 1
        tree.__dict__["_p0_audit_n"] = n
        return n % int(AUDIT_EVERY) == 0
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def audit_result(claim_ok: bool) -> None:
    """The audit claim after a "refuse" answer: it SUCCEEDED = the answer was wrong (HARM line + warning)."""
    try:
        fe = _fe()
        if fe is None:
            return
        fe.count(ROOM, "refuse_audit")
        if claim_ok:
            fe.count(ROOM, "refuse_wrong")
            logger.warning("P0-SCHEDFREE HARM fn=F1 claim_would_refuse said 'refuse' but the audit claim SUCCEEDED (the room was there; "
                           "the node would have stayed un-backed)")
    except Exception:  # noqa: BLE001
        pass


def blocked(reason: str) -> None:
    """B7: a silent False of the room question (no pool / backend / hash): named once per reason."""
    try:
        _on("f1_block_" + reason, True, "P0-SCHEDFREE BLOCKED fn=F1 claim_would_refuse reason=%s (no room question: the claim decides)",
            reason)
    except Exception:  # noqa: BLE001
        pass


def first_claim(ok: bool) -> None:
    try:
        fe = _fe()
        if fe is not None:
            fe.count(ROOM, "first_claim_ok" if ok else "first_claim_refused")
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------------------------------ F2
def sweep_end(tree: Any, stats: Dict[str, Any], attempts: int, background: bool) -> None:
    """End of ``publish_unbacked_sweep``: the sweep's ms and attempts (F2), the solo host's ledger length (F-R12)."""
    try:
        fe = _fe()
        if fe is None:
            return
        unb = int(stats.get("unbacked", 0))
        if unb or attempts:
            fe.count(SWEEP, "sweep_ms_sum", float(stats.get("sweep_ms", 0.0)))   # B4: every sweep, for the wall-clock share
            if int(stats.get("issued", 0)) == 0:
                fe.observe(SWEEP, float(stats.get("sweep_ms", 0.0)))           # B4: the metric = the futile sweeps
            fe.count(SWEEP, "attempts", attempts)
            fe.count(SWEEP, "unbacked", unb)
            fe.count(SWEEP, "skipped", int(stats.get("arena_full_skipped", 0)))
            fe.count(SWEEP, "room_censuses", int(stats.get("room_censuses", 0)))
            fe.count(SWEEP, "room_memo_hits", int(stats.get("room_memo_hits", 0)))
            if stats.get("room_censuses") or stats.get("room_memo_hits"):
                _on("f2_state", "on", "P0-SCHEDFREE ON fn=F2 publish_unbacked_sweep (one room census per sweep, a refused top answers for "
                    "its chain; port of htsglang c4b0eb1f88) inputs: unbacked=%d attempts=%d refused=%d skipped=%d room_censuses=%s "
                    "room_memo_hits=%s sweep_ms=%.1f background=%d",
                    unb, attempts, int(stats.get("refused", 0)), int(stats.get("arena_full_skipped", 0)),
                    stats.get("room_censuses", 0), stats.get("room_memo_hits", 0), float(stats.get("sweep_ms", 0.0)),
                    int(bool(background)))
        from flliper.srt.mem_cache import form_a_host_shadow as _r12

        if _r12.solo_no_ledger():
            ss = _r12.solo_stats()
            fe.observe(R12, float(len(_r12._S.ledger)))
            fe.count(R12, "skipped_state", max(0, ss["skipped_state"] - int(_SAID.get("r12_ss", 0))))
            fe.count(R12, "skipped_push", max(0, ss["skipped_push"] - int(_SAID.get("r12_sp", 0))))
            fe.count(R12, "transit_kept", max(0, ss["transit_kept"] - int(_SAID.get("r12_tk", 0))))
            _SAID["r12_ss"], _SAID["r12_sp"], _SAID["r12_tk"] = ss["skipped_state"], ss["skipped_push"], ss["transit_kept"]
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------------------------------ F-R12
def r12_gate(active: bool, detached: bool, switch: bool, role: Any = "host") -> None:
    """The first decision of ``solo_no_ledger`` on each side: ON with its inputs / BLOCKED with its reason. ``role`` is what
    ``form_a_host_shadow.role()`` answers now (B6): the ON line is only claimed for a host shadow that is on."""
    try:
        if active and role == "host":
            _on("r12_state", "on", "P0-SCHEDFREE ON fn=F-R12 R12 host-shadow writes skipped (the detached Form B solo host drains no "
                "ledger) inputs: detached=%d switch=%d role=%s", int(detached), int(switch), role)
        elif active:
            _on("r12_state", "norole", "P0-SCHEDFREE BLOCKED fn=F-R12 reason=no_shadow_role (role()=%s: the R12 host shadow is off on this "
                "process, nothing to skip)", role)
        elif detached and not switch:
            _on("r12_state", "off", "P0-SCHEDFREE BLOCKED fn=F-R12 reason=switch_off (FLLIPER_PDFLIP_R12_SOLO_NO_LEDGER=0: the host-"
                "shadow ledger is written and bounded)")
        elif not detached:
            _on("r12_state", "group", "P0-SCHEDFREE BLOCKED fn=F-R12 reason=not_detached (a Form A group or a classic boot drains the "
                "ledger at its request broadcast: unchanged)")
    except Exception:  # noqa: BLE001
        pass
