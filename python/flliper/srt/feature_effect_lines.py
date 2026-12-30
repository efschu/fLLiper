# SPDX-License-Identifier: Apache-2.0
"""FEATURE-EFFECT lines of the strands' features (strand 6 telemetry; framework: feature_effect.py). Each function is
ONE call from the owning module (named in its docstring with the strand); the feature's hypothesis, its derived physics (or "unknown") and its
verdict rule live here, so the strands' files carry a single line. Never raises.

* ``pdconc-deadline`` (formhp_pdconc._pass_vs_promise, strand 5): a deadline-bound serial chunk's wall against the deadline it was cut for.
* ``pdconc-curve`` (formhp_pdconc pass_deadline_rows / _close_turn, formhp-pdcurve-1103, Paket 2b): prefill rows/s beside a decoding seat; K2 per turn:
  decode time >= decode_share x chunk time, decode-round p50/p90, the seats' mean decode rate; the pause behind a wide pass is reported, not judged.
* ``stream-all-price`` (formhp_cold_stream.StreamAllPolicy.note_pass, Paket 2a): the chosen mode's pass price over the other mode's measured price,
  the exploration cost.
* ``chunk-fit-ceiling`` (formhp_chunk_fit width decision, strand 4): the chunk's room against the card's physical room (ledger ceiling).
* ``kv-stream`` (formhp_kvstream counters_line, strand 5): the resident ring's hit rate, its need against its size, overflow.
* ``arena-drop`` (arena_pool claim-time drop #1427, strand 4): the scheduler thread's time per drop, pages lost without an L3 copy.
* ``pendfree`` (formhp_pendfree.note_pass_profile via FORMHP-PF-LAYERMEM, formhp-pendfree-1104): the prefill pass's pending payload per row against
  one window's payload in flight.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, Optional, Sequence, Tuple

from flliper.srt import feature_effect as fe

# ---- pdconc-deadline --------------------------------------------------------------------------------------------------------------------
PD = "pdconc-deadline"
#: hypothesis (formhp-k4-deadline-1102 / formhp-k5-line-1102): a deadline-bound pass ends within its deadline -- over_ms = wall - deadline <= 0;
#: physics DERIVED per pass: every chunk pays the fixed part a of its line, so no pass can end before a: the floor of over is max(0, a - deadline)
PD_TARGET_MS = 0.0
#: the model is off when the pass's wall misses its prediction by more than this (median of |wall / predicted - 1|)
PD_PRED_TOL = 0.25
#: the line has warmed up once it holds this many measured rounds (formhp_chunk_fit PREFILL_FIT_MIN_ROUNDS, 8)
PD_WARM_ROUNDS = 8


def _pd_physics(f, win_s) -> Tuple[Optional[float], str]:
    fl = f.samples.get("over_floor", [])
    return (fe.pct(fl, 0.5) if fl else None), "max(0,a-deadline)_p50:every_chunk_pays_its_fixed_part_a"


def _pd_verdict(f, win_s):
    n = int(f.seen.get("metric", 0))
    seed = int(f.counters.get("seed_after_warmup", 0))
    errs = f.samples.get("pred_err", [])
    err50 = fe.pct(errs, 0.5) if errs else 0.0
    rules = ",".join(f"{k[5:]}:{int(v)}" for k, v in sorted(f.counters.items()) if k.startswith("rule:")) or "-"
    srcs = ",".join(f"{k[4:]}:{int(v)}" for k, v in sorted(f.counters.items()) if k.startswith("src:")) or "-"
    a50 = fe.pct(f.samples.get("a", []), 0.5)
    b50 = fe.pct(f.samples.get("b", []), 0.5)
    extra = (f"passes={n} rules={rules} srcs={srcs} pred_err_p50={err50:.2f} a_p50={fe.fmt(a50)} b_p50={b50:.4f} "
             f"seed_after_warmup={seed} by_bound={int(f.counters.get('by_bound', 0))} over_deadline_p90={fe.fmt(fe.pct(f.samples.get('over_deadline', []), 0.9) if f.samples.get('over_deadline') else 0.0)}")
    if n and seed * 2 > n:
        return "HARM", f"{seed} of {n} passes priced with the seed line after the warm-up", extra
    if err50 > PD_PRED_TOL:
        return "IMPL_GAP", f"the line misses the chunk walls by {err50:.0%} at the median", extra
    phys, _src = fe.physics_of(f, win_s)
    v = fe.pct(f.samples.get("metric", []), 0.9)
    if v <= max(PD_TARGET_MS, (phys or 0.0)) + 1e-9:
        return ("OK" if v <= PD_TARGET_MS else "AT_PHYSICS"), f"over p90 {fe.fmt(v)} ms (floor {fe.fmt(phys or 0.0)})", extra
    return "IMPL_GAP", f"over p90 {fe.fmt(v)} ms above the floor {fe.fmt(phys or 0.0)} ms", extra


def pdconc_pass(rows: int, wall_ms: float, promise: Dict[str, Any], over_ms: float) -> None:
    """formhp_pdconc._pass_vs_promise (strand 5), after its DEADLINE pass line: ``promise`` = the pass's _PROMISE copy."""
    try:
        fe.register(PD, "over_ms=wall-deadline_per_bound_pass", PD_TARGET_MS, None, cost="prefill_rate_for_the_decode_turn",
                    physics_src="unknown(no_bound_pass)", verdict_fn=_pd_verdict, physics_fn=_pd_physics)
        a = float(promise.get("a", 0.0) or 0.0)
        d = float(promise.get("deadline", 0.0) or 0.0)
        pred = float(promise.get("pred", 0.0) or 0.0)
        # Package 2 (review M6): an EFFICIENCY / curve-priced pass was cut for its own bound (the wide chunk
        #  takes MORE than the deadline by design), so its metric is the wall against that BOUND; the overrun of the deadline stays as a component.
        # Without this the line reports a permanent IMPL_GAP for every wide pass.
        rule = str(promise.get("rule", "-"))
        bound = float(promise.get("bound", 0.0) or 0.0)
        by_bound = rule in ("efficiency", "tail", "nocap") and bound > 0.0
        fe.observe(PD, float(wall_ms) - bound * (1.0 + PD_PRED_TOL) if by_bound else float(over_ms))   # within the model's own tolerance (pred_err below)
        if by_bound:
            fe.observe(PD, float(over_ms), key="over_deadline")
            fe.count(PD, "by_bound")
        fe.observe(PD, 0.0 if by_bound else max(0.0, a - d), key="over_floor")
        fe.observe(PD, a, key="a")
        fe.observe(PD, float(promise.get("b", 0.0) or 0.0), key="b")
        if pred > 0:
            fe.observe(PD, abs(float(wall_ms) / pred - 1.0), key="pred_err")
        fe.count(PD, "rule:" + str(promise.get("rule", "-")))
        src = str(promise.get("src", "-"))
        fe.count(PD, "src:" + src)
        if "seed" in src and int(promise.get("n", 0) or 0) >= PD_WARM_ROUNDS:
            fe.count(PD, "seed_after_warmup")
    except Exception:  # noqa: BLE001
        pass


# ---- pdconc-curve ------------------------------------------------------------------------------------------------------------------------
PDC = "pdconc-curve"
#: hypothesis (formhp-pdcurve-1103, Paket 2b, Basalt generate.cpp:8922-8924, 9018, 9706-9713):
#: priced on the measured pass curve, a long prompt beside a decoding seat runs in WIDE chunks (the cost per row stops falling after a few thousand
#: rows) and the seats then decode for ``decode_share`` (0.5) x the chunk's time. The metric is the prefill rate beside the decode -- rows / (chunk_ms +
#: turn_ms) per pass, higher is better; physics DERIVED per window = the curve's best rows/s (max r / W(r)) x 1 / (1 + decode_share); target = 0.5 x
#: physics (the 1:1 policy of the efficiency rule). 230au (5054 rows on a 519k prefix, 832/896-row passes): ~255 rows/s.
#: K2 of the package plan (review B5): per turn (a) decode time >= decode_share x chunk time, (b) the decode ROUNDS' p50 / p90, (c) the seats' mean
#: decode rate (rounds/s over pass + turn). ONE longer pause behind a wide pass is ACCEPTED: the pause (``stall_ms``) is reported, it is NO
#: verdict input -- ``decode_gap_ms_p90`` of the old draft (pause + rounds, against the 1000 ms deadline) is gone. HARM = (a) violated in more than
#: ``PDC_SHARE_MISS_MAX`` of the turns (a turn that ended because its seats finished or no round could run is counted apart: ``turns_short``).
PDC_TARGET_SHARE = 0.5
PDC_PRED_TOL = 0.25
#: decode rounds of one turn entered as samples (bounded: a long turn's equal rounds say nothing more)
PDC_ROUNDS_PER_TURN = 64
#: K3 queue target (ms): a short request that arrives when a pass starts waits at most pass + turn (span). With no deadline cap on the width (p2wide-1103) the
#: pass can be long (16k rows ~ 6.3 s), so the span p99 and the count of spans above this target are LIVE CHECK POINTS (reported, no verdict input; an upper
#: bound on the pause is added only for a measured reason, never as a cap on the width).
PDC_K3_QUEUE_TARGET_MS = 3700.0
#: K2 (a): a turn counts as meeting the share when its decode time >= this fraction of ``decode_share x chunk_ms`` (a round is not cut mid-way)
PDC_SHARE_SLACK = 0.9
#: ... and the package aborts on (a) when more than this share of the turns missed it
PDC_SHARE_MISS_MAX = 0.1
#: K2 (b): decode rounds inside the turns: p90 over p50 above this (with at least PDC_ROUNDS_MIN rounds) = rounds are stretched; a round > 3 x p50 counts as slow
PDC_ROUND_P90_OVER_P50 = 2.0
PDC_ROUNDS_MIN = 20
PDC_SLOW_ROUND = 3.0
#: K2 (c): the seats' token rate over pass + turn against (rate without prefill x the time share the turn gives them) -- at least this, over >= PDC_RATIO_MIN_N turns
PDC_SEAT_RATE_MIN = 0.9
PDC_RATIO_MIN_N = 5


def _pdc_share() -> Tuple[float, float]:
    try:
        from flliper.srt import formhp_pdconc as _pdc

        return float(_pdc.decode_share()), float(_pdc.deadline_ms())
    except Exception:  # noqa: BLE001
        return 0.5, 1000.0


def _pdc_physics(f, win_s) -> Tuple[Optional[float], str]:
    best = f.samples.get("best_rows_s", [])
    if not best:
        return None, "unknown(no_curve)"
    share, _d = _pdc_share()
    return fe.pct(best, 0.5) / (1.0 + share), "curve_best_rows_per_s/(1+decode_share)"


def _pdc_verdict(f, win_s):
    c = f.counters
    m = f.samples.get("metric", [])
    rounds = f.samples.get("round_ms", [])
    stalls = f.samples.get("stall_ms", [])
    spans = f.samples.get("span_ms", [])
    rates = f.samples.get("seat_tok_s", [])
    ratios = f.samples.get("seat_vs_ref", [])
    shares = f.samples.get("share", [])
    errs = f.samples.get("pred_err", [])
    share, dl = _pdc_share()
    phys, _src = _pdc_physics(f, win_s)
    target = PDC_TARGET_SHARE * phys if phys else None
    rules = ",".join(f"{k[5:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("rule:")) or "-"
    turns = int(c.get("turns_full", 0))
    miss = int(c.get("share_miss", 0))
    r50 = fe.pct(rounds, 0.5) if rounds else 0.0
    r90 = fe.pct(rounds, 0.9) if rounds else 0.0
    slow = int(c.get("slow_rounds", 0))
    extra = (f"turns={len(m)} prefill_rows_s_p50={fe.fmt(fe.pct(m, 0.5) if m else 0.0)} "
             f"turn_share_p50={fe.fmt(fe.pct(shares, 0.5) if shares else 0.0)} share_target={share:.2f} share_miss={miss}/{turns} turns_short={int(c.get('turns_short', 0))} "
             f"decode_rounds={len(rounds)} decode_round_ms_p50={fe.fmt(r50)} decode_round_ms_p90={fe.fmt(r90)} slow_rounds={slow} "
             f"seat_tok_s_mean={fe.fmt(sum(rates) / len(rates) if rates else 0.0)} seat_vs_ref_p50={fe.fmt(fe.pct(ratios, 0.5) if ratios else 0.0)} (n={len(ratios)}) "
             f"pause_ms_p50={fe.fmt(fe.pct(stalls, 0.5) if stalls else 0.0)} pause_ms_p90={fe.fmt(fe.pct(stalls, 0.9) if stalls else 0.0)} "
             f"pause_ms_p99={fe.fmt(fe.pct(stalls, 0.99) if stalls else 0.0)} pause_ms_max={fe.fmt(max(stalls) if stalls else 0.0)} (one longer pause accepted, no verdict input) "
             f"k3_queue_span_ms_p90={fe.fmt(fe.pct(spans, 0.9) if spans else 0.0)} k3_queue_span_ms_p99={fe.fmt(fe.pct(spans, 0.99) if spans else 0.0)} "
             f"k3_span_over_target={int(c.get('span_over_k3', 0))}/{turns} (target <= {PDC_K3_QUEUE_TARGET_MS:.0f} ms; check point, no verdict input) "
             f"decisions_curve={int(c.get('curve', 0))} decisions_line={int(c.get('line', 0))} rules={rules} "
             f"reserve_unfit_ms={fe.fmt(c.get('reserve_unfit_ms', 0.0))} pred_err_p50={fe.fmt(fe.pct(errs, 0.5) if errs else 0.0)} "
             f"target_rows_s={fe.fmt(target or 0.0)} decode_share={share:.2f} deadline_ms={dl:.0f}")
    if not m:
        return "NO_EFFECT", "no prefill pass beside a decoding seat in the window", extra
    if not int(c.get("curve", 0)):
        return "NO_EFFECT", "no width priced on the curve (too few buckets measured, or FLLIPER_FORMHP_PDCONC_CURVE=0)", extra
    # K2 (a): a full turn that gave the seats no decode round or less than the share of the chunk time; (b): slow rounds one by one; (c): the seats' token rate
    # against the same seats' rate with no prefill (the reference), scaled by the time share the turn structure gives them (review M4)
    if turns and miss > PDC_SHARE_MISS_MAX * turns:
        return "HARM", f"K2(a): the seats got no decode round or < {PDC_SHARE_SLACK:.0%} of {share:.2f} x the chunk time in {miss} of {turns} turns", extra
    if rounds and r50 > 0.0 and r90 > PDC_ROUND_P90_OVER_P50 * r50 and len(rounds) >= PDC_ROUNDS_MIN:
        return "IMPL_GAP", (f"K2(b): decode-round p90 {fe.fmt(r90)} ms > {PDC_ROUND_P90_OVER_P50:g} x p50 {fe.fmt(r50)} ms over {len(rounds)} rounds "
                            f"({slow} slow): the rounds inside a turn are stretched"), extra
    if len(ratios) >= PDC_RATIO_MIN_N and fe.pct(ratios, 0.5) < PDC_SEAT_RATE_MIN:
        return "IMPL_GAP", (f"K2(c): the seats' decode rate over pass + turn is {fe.pct(ratios, 0.5):.2f} of what their rate without prefill allows at this "
                            f"time share (< {PDC_SEAT_RATE_MIN:.2f})"), extra
    if errs and fe.pct(errs, 0.5) > PDC_PRED_TOL:
        return "IMPL_GAP", f"the curve misses the pass walls by {fe.pct(errs, 0.5):.0%} at the median", extra
    v = fe.pct(m, 0.5)
    if target is None:
        return "NO_EFFECT", "no curve physics in the window", extra
    if v >= target:
        return "OK", f"prefill p50 {fe.fmt(v)} rows/s >= target {fe.fmt(target)} (0.5 x physics {fe.fmt(phys)})", extra
    return "IMPL_GAP", f"prefill p50 {fe.fmt(v)} rows/s < target {fe.fmt(target)} (physics {fe.fmt(phys)})", extra


def _pdc_register() -> None:
    fe.register(PDC, "prefill_rows_per_s_beside_decode", 0.0, None, cost="one_longer_decode_pause_per_wide_pass", lower_is_better=False,
                physics_src="curve_best_rows_per_s/(1+decode_share)", verdict_fn=_pdc_verdict, physics_fn=_pdc_physics)


def pdconc_curve_decision(rule: str, curve_used: bool, reserve_unfit_ms: float) -> None:
    """formhp_pdconc.pass_deadline_rows (formhp-pdcurve-1103): one width decision -- which model priced it, the reserve the fit removed."""
    try:
        _pdc_register()
        fe.count(PDC, "curve" if curve_used else "line")
        fe.count(PDC, "rule:" + str(rule))
        if reserve_unfit_ms > 0.0:
            fe.count(PDC, "reserve_unfit_ms", float(reserve_unfit_ms))
    except Exception:  # noqa: BLE001
        pass


def pdconc_curve_pass(wall_ms: float, pred_ms: float) -> None:
    """formhp_pdconc._pass_vs_promise: a curve-priced pass's measured wall against the curve's prediction."""
    try:
        _pdc_register()
        if pred_ms > 0.0:
            fe.observe(PDC, abs(float(wall_ms) / float(pred_ms) - 1.0), key="pred_err")
    except Exception:  # noqa: BLE001
        pass


def pdconc_curve_turn(rows: int, chunk_ms: float, turn_ms: float, decodes: int, best_rows_s: float, *, reason: str = "",
                      rounds_ms: Sequence[float] = (), tokens_per_seat: Optional[float] = None, ref_tok_s: float = 0.0) -> None:
    """formhp_pdconc._close_turn: the serial pass (``rows``, ``chunk_ms`` incl. its scheduling) and the decode turn after it (K2, review B5 / M4):
    ``rounds_ms`` = the turn's REAL decode rounds (each hold to the next), ``tokens_per_seat`` = output tokens per seat over the turn,
    ``ref_tok_s`` = the seats' token rate with no prefill (0 = not measured yet)."""
    try:
        _pdc_register()
        span = float(chunk_ms) + float(turn_ms)
        if rows <= 0 or span <= 0.0:
            return
        share, _dl = _pdc_share()
        fe.observe(PDC, float(rows) * 1e3 / span)
        fe.observe(PDC, float(chunk_ms), key="stall_ms")           # the pause behind the pass: reported, never a verdict input
        fe.observe(PDC, span, key="span_ms")                        # pass + turn: the longest a short request that arrived at the pass start waits (K3 queue)
        if span > PDC_K3_QUEUE_TARGET_MS:
            fe.count(PDC, "span_over_k3")
        if float(chunk_ms) > 0.0:
            fe.observe(PDC, float(turn_ms) / float(chunk_ms), key="share")
        rr = [float(x) for x in list(rounds_ms)[:PDC_ROUNDS_PER_TURN] if float(x) > 0.0]
        for x in rr:
            fe.observe(PDC, x, key="round_ms")
        if len(rr) >= 3:
            med = sorted(rr)[len(rr) // 2]
            slow = sum(1 for x in rr if x > PDC_SLOW_ROUND * med)
            if slow:
                fe.count(PDC, "slow_rounds", float(slow))
        if tokens_per_seat is not None and tokens_per_seat >= 0.0:
            rate = float(tokens_per_seat) / span * 1e3                 # tokens/s per seat over pass + turn
            fe.observe(PDC, rate, key="seat_tok_s")
            if ref_tok_s > 0.0:
                ideal = float(ref_tok_s) * share / (1.0 + share)       # the seats decode for share x chunk of every (1 + share) x chunk
                if ideal > 0.0:
                    fe.observe(PDC, rate / ideal, key="seat_vs_ref")
        # (a): a full turn that ended 'budget' must have given the seats >= PDC_SHARE_SLACK of share x chunk time AND at least one decode round; a turn that
        # ended because no hold produced a decode round is a miss (the seats waited a whole pass and got nothing); the read ending / no seats is no miss
        if str(reason) in ("no-seats", "read-done"):
            fe.count(PDC, "turns_short")
        else:
            fe.count(PDC, "turns_full")
            if str(reason) == "no-decode" or int(decodes) <= 0 or float(turn_ms) < PDC_SHARE_SLACK * share * float(chunk_ms):
                fe.count(PDC, "share_miss")
        if best_rows_s > 0.0:
            fe.observe(PDC, float(best_rows_s), key="best_rows_s")
    except Exception:  # noqa: BLE001
        pass


# ---- stream-all-price -------------------------------------------------------------------------------------------------------------------
SAP = "stream-all-price"
#: hypothesis (formhp-streamprice-1103, Paket 2a): the mode a pass runs in is the one with the lower measured price. Metric = the pass's ms/row over the
#: OTHER mode's measured ms/row at the same width bucket and prefix class (lower is better, target <= 1.0: the chosen mode is not dearer than the one
#: not chosen); physics unknown (the other mode's price is itself a measurement). 230au: band 448-640 rows, stream-all 1285 ms against routed 824 ms
#: (n=144 / n=94, prefix 232k / 160k): a ratio of ~1.56 for the model's choice -- the target says the price rule must bring it to <= 1.0.
#: Cost: the exploration passes (``explore_passes``, ``explore_extra_ms`` known, ``explore_unknown`` whose native price was not yet measured);
#: HARM when the known exploration cost exceeds 2 % of the prefill wall seen (the package's abort line).
SAP_TARGET = 1.0
SAP_HARM_RATIO = 1.05
SAP_MIN_N = 20
SAP_COST_FRAC = 0.02


def _sap_verdict(f, win_s):
    c = f.counters
    m = f.samples.get("metric", [])
    n_all = int(c.get("passes", 0))
    wall = float(c.get("wall_ms", 0.0))
    extra_ms = float(c.get("explore_extra_ms_last", 0.0))
    ex = (f"passes={n_all} compared={len(m)} native={int(c.get('native', 0))} explored={int(c.get('explored', 0))} routed={int(c.get('routed', 0))} "
          f"stream_all={int(c.get('stream_all', 0))} in_band={int(c.get('in_band', 0))} explore_passes={int(c.get('explore_passes_last', 0))} "
          f"explore_extra_ms={extra_ms:.0f} explore_unknown={int(c.get('explore_unknown_last', 0))} explore_share_pct={100.0 * extra_ms / wall if wall > 0 else 0.0:.2f} "
          f"threshold={int(c.get('threshold_last', 0))}")
    if not n_all:
        return "NO_EFFECT", "no prefill pass in the window", ex
    if wall > 0 and extra_ms > SAP_COST_FRAC * wall and extra_ms > 2000.0:
        return "HARM", f"exploration cost {extra_ms:.0f} ms is {100.0 * extra_ms / wall:.1f} % of the prefill wall (limit {100.0 * SAP_COST_FRAC:.0f} %)", ex
    if not m:
        return "NO_EFFECT", "no pass had the other mode's price measured in its cell (model decides everywhere)", ex
    v = fe.pct(m, 0.5)
    if len(m) >= SAP_MIN_N and v > SAP_HARM_RATIO:
        return "HARM", f"the chosen mode is {v:.2f}x the other mode's price at the median (n={len(m)})", ex
    if v <= SAP_TARGET:
        return "OK", f"chosen/other price p50 {v:.2f} <= {SAP_TARGET:.2f}", ex
    return "IMPL_GAP", f"chosen/other price p50 {v:.2f} > {SAP_TARGET:.2f} (n={len(m)})", ex


def stream_all_price(rows: int, mode: str, explored: bool, ratio: float, explore_passes: int, explore_extra_ms: float, explore_unknown: int,
                     wall_seen_ms: float, threshold: int, in_band: bool = False) -> None:
    """formhp_cold_stream.StreamAllPolicy.note_pass (Paket 2a): one plain pass -- its price over the other mode's (ratio < 0 = the other mode's price
    was not measured in the cell)."""
    try:
        fe.register(SAP, "chosen_over_other_pass_price_ratio", SAP_TARGET, None, cost="exploration_passes_in_256_1300_rows", lower_is_better=True,
                    physics_src="unknown(the_other_mode_price_is_itself_measured)", verdict_fn=_sap_verdict)
        fe.count(SAP, "passes")
        fe.count(SAP, str(mode))
        if explored:
            fe.count(SAP, "explored")
        else:
            fe.count(SAP, "native")
        if in_band:
            fe.count(SAP, "in_band")
        if ratio >= 0.0 and not explored:
            fe.observe(SAP, float(ratio))
        f = fe._FEATURES.get(SAP)
        if f is not None:
            f.counters["wall_ms"] = float(wall_seen_ms)   # cumulative gauges of the policy (the verdict reads the last value)
            f.counters["explore_extra_ms_last"] = float(explore_extra_ms)
            f.counters["explore_passes_last"] = float(explore_passes)
            f.counters["explore_unknown_last"] = float(explore_unknown)
            f.counters["threshold_last"] = float(threshold)
    except Exception:  # noqa: BLE001
        pass


# ---- chunk-fit-ceiling ------------------------------------------------------------------------------------------------------------------
CF = "chunk-fit-ceiling"
#: hypothesis (formhp-k4-overbook-1102): a chunk is priced against the card's physical room and uses most of it -- room_use = avail / physical
#: room >= 0.9; physics = 1.0, DERIVED: the physical room (NVML total - booked without this chunk - user reserve - near-OOM) is the ledger's
#: hard bound, no chunk can have more
CF_TARGET, CF_PHYSICS = 0.9, 1.0
#: more than this share of the passes held by a ceiling the allocator shows > 512 MiB beyond = a booking above the real use narrows the chunks
CF_PESSIMISTIC_SHARE = 0.2


def _cf_verdict(f, win_s):
    n = int(f.counters.get("passes", 0))
    ceil = int(f.counters.get("ceiling_bound", 0))
    pess = int(f.counters.get("pessimistic", 0))
    anc = int(f.counters.get("anchor_bound", 0))
    gaps = f.samples.get("gap_mib", [])
    extra = (f"passes={n} ceiling_bound={ceil} pessimistic={pess} gap_mib_p90={fe.fmt(fe.pct(gaps, 0.9) if gaps else 0.0)} "
             f"anchor_unmeasured={anc} cap_p50={fe.fmt(fe.pct(f.samples.get('cap', []), 0.5))}")
    if n and pess > CF_PESSIMISTIC_SHARE * n:
        return "IMPL_GAP", f"{pess} of {n} passes held by a ledger ceiling the allocator shows beyond (a booking above the real use)", extra
    if not f.samples.get("metric"):
        return "NO_EFFECT", "no pass with a physical room known (ledger ceiling off / no ledger)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def chunk_fit(avail_bytes: int, room_bytes: Optional[int], ceiling_bound: bool, gap_mib: int, anchor_bound: bool, cap_rows: int) -> None:
    """formhp_chunk_fit width decision (strand 4), after ``self._avail = avail``: ``room_bytes`` = the ledger's physical room + plan line (None =
    no ledger), ``ceiling_bound`` = it cut avail, ``gap_mib`` = what the allocator showed beyond it, ``anchor_bound`` = the unmeasured clamp."""
    try:
        fe.register(CF, "room_use=avail/physical_room", CF_TARGET, CF_PHYSICS, cost="-", lower_is_better=False,
                    physics_src="1.0=the_physical_room_is_the_ledger's_hard_bound", verdict_fn=_cf_verdict)
        fe.count(CF, "passes")
        if room_bytes is not None and room_bytes > 0:
            fe.observe(CF, min(1.0, float(avail_bytes) / float(room_bytes)))
        if ceiling_bound:
            fe.count(CF, "ceiling_bound")
        if gap_mib and gap_mib > 512:
            fe.count(CF, "pessimistic")
            fe.observe(CF, float(gap_mib), key="gap_mib")
        if anchor_bound:
            fe.count(CF, "anchor_bound")
        fe.observe(CF, float(cap_rows), key="cap")
    except Exception:  # noqa: BLE001
        pass


# ---- kv-stream ----------------------------------------------------------------------------------------------------------------------------
KV = "kv-stream"
#: hypothesis (formhp-kvstream-1102): the resident ring serves the attended blocks -- hit >= 95 % of the lookups (the commit names no number:
#: 95 % is the inventory's first reading, 96 % in 145213); physics unknown (no derivation of the compulsory misses of a load); an overflow
#: (blocks masked: attention without its K/V) is HARM
KV_TARGET = 95.0


def _kv_verdict(f, win_s):
    ov = int(f.counters.get("overflow", 0))
    need = f.samples.get("need_share", [])
    extra = (f"max_need_share_p90={fe.fmt(fe.pct(need, 0.9) if need else 0.0)} overflow_windows={ov} "
             f"ring_drops={int(f.counters.get('ring_drops', 0))} uplink_resolve_mib_s_p50={fe.fmt(fe.pct(f.samples.get('resolve_mibs', []), 0.5))} "
             f"uplink_staging_mib_s_p50={fe.fmt(fe.pct(f.samples.get('staging_mibs', []), 0.5))} resolve_ms=unmeasured(in_graph)")
    if ov:
        return "HARM", f"ring overflow in {ov} line(s): blocks were masked", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


_KV_PREV: Dict[str, Any] = {}


def kvstream(hit_pct: float, max_need: int, slots: int, overflow: int, ring_drops: int, misses: int, miss_bytes: int, staging_bytes: int,
             now: Optional[float] = None) -> None:
    """formhp_kvstream counters_line (strand 5): the summed counters of one periodic line (cumulative; the hook takes the deltas)."""
    try:
        import time as _t

        fe.register(KV, "hit_pct", KV_TARGET, None, cost="ring_vram+uplink", lower_is_better=False,
                    physics_src="unknown(no_derivation_of_compulsory_misses)", verdict_fn=_kv_verdict)
        t = _t.monotonic() if now is None else float(now)
        fe.observe(KV, float(hit_pct))
        if slots > 0:
            fe.observe(KV, float(max_need) / float(slots), key="need_share")
        if overflow:
            fe.count(KV, "overflow")
        prev = _KV_PREV.get("p")
        _KV_PREV["p"] = (t, int(ring_drops), int(miss_bytes), int(staging_bytes))
        if prev is not None and t > prev[0]:
            dt = t - prev[0]
            fe.count(KV, "ring_drops", max(0, int(ring_drops) - prev[1]))
            fe.observe(KV, max(0, int(miss_bytes) - prev[2]) / dt / 2 ** 20, key="resolve_mibs")
            fe.observe(KV, max(0, int(staging_bytes) - prev[3]) / dt / 2 ** 20, key="staging_mibs")
    except Exception:  # noqa: BLE001
        pass


# ---- kvstream-miss (formhp-d2b1-1104 / D2b-1b: the H5a split as its own reading) -------------------------------------------------------------
KVM = "kvstream-miss"
#: hypothesis (plan v8 D2b, the H5a counter): the miss split names the lever for the streamed KV load -- misses whose block the CLOCK SWEEP pushed out
#: within the last k resolves are recoverable by a bigger ring; every other miss (fresh rows, long-dead context, coherence leaves: a foreign
#: invalidation, a whole-map drop -- review G1/G2 stamps those -1) only hides behind attention by overlapping the copies with it. No graded OK here:
#: the verdict is the FINDING which side holds the majority of the window's misses at p50 (the line is the half -- the side with more misses is the
#: lever that touches more of them): verdict RING at share >= half, OVERLAP below, NO_EFFECT for an empty window like every instrument line. The two
#: labels sit beside the graded vocabulary; the VictoriaMetrics code maps them to the unknown code by design (the log line is the record), why carries
#: the reading itself. Window = the DIFF of two consecutive lines (review H1), not the boot sum.
KVM_RING_SHARE = 0.5
_KVM_PREV: Dict[str, Any] = {}


def _kvm_verdict(f, win_s):
    m = f.samples.get("metric", [])
    mp = f.samples.get("misses_per_call", [])
    extra = (f"lines={int(f.counters.get('lines', 0))} misses_per_call_p50={fe.fmt(fe.pct(mp, 0.5) if mp else 0.0)} "
             f"avg_set_p50={fe.fmt(fe.pct(f.samples.get('avg_set', []), 0.5))} resolve_us_p50={fe.fmt(fe.pct(f.samples.get('resolve_us', []), 0.5))} "
             f"copy_us_p50={fe.fmt(fe.pct(f.samples.get('copy_us', []), 0.5))} "
             f"(ev_share = evicted / all misses OF THE WINDOW between two lines; avg_set = ring need of one request; the us fields are %globaltimer "
             f"windows per layer-call)")
    if not m:
        return "NO_EFFECT", "no line with new misses in the window", extra
    v = fe.pct(m, 0.5)
    if v >= KVM_RING_SHARE:
        return "RING", f"ev_share p50 {v:.0%} >= half: most misses were evicted inside the window -- a bigger ring takes them", extra
    return "OVERLAP", f"ev_share p50 {v:.0%} < half: most misses are fresh rows / long-dead context -- only overlapping copy and attention helps", extra


def _kvm_reg():
    fe.register(KVM, "evicted_share_of_misses", KVM_RING_SHARE, None, cost="+ring_vram_or_copy_overlap", lower_is_better=False,
                physics_src="none_derived(the_split_is_a_reading_not_a_bound)", verdict_fn=_kvm_verdict)


def kvstream_miss(misses: int, misses_evicted: int, calls: int, wset_sum: int, resolve_ns: int, copy_ns: int) -> None:
    """formhp_kvstream counters_line (formhp-d2b1-1104, review H1): the H5a split of one printed periodic line. The counters arrive CUMULATIVE since
    boot (ctl sums) -- the window values are the DIFF to the previous line, the same pattern _KV_PREV uses for the uplink rates. Feeding boot sums
    made the window a boot mean: a load change flipped the RING/OVERLAP reading only once it outweighed the whole history. Observed only when the
    window saw misses (d_misses > 0); the first line sets the baseline (NO_EFFECT until a window with misses exists); a selftest ctl zero (negative
    delta) is clamped and only moves the baseline."""
    try:
        cur = (int(misses), int(misses_evicted), int(calls), int(wset_sum), int(resolve_ns), int(copy_ns))
        prev = _KVM_PREV.get("p")
        _KVM_PREV["p"] = cur
        _kvm_reg()
        fe.count(KVM, "lines")
        if prev is None:
            return
        d_miss, d_ev, d_calls = max(0, cur[0] - prev[0]), max(0, cur[1] - prev[1]), max(0, cur[2] - prev[2])
        if d_miss <= 0 or d_calls <= 0:
            return
        fe.observe(KVM, d_ev / d_miss)                                                    # the main metric: the WINDOW's evicted share
        fe.observe(KVM, d_miss / d_calls, key="misses_per_call")
        fe.observe(KVM, max(0, cur[3] - prev[3]) / d_calls, key="avg_set")
        fe.observe(KVM, max(0, cur[4] - prev[4]) / d_calls / 1e3, key="resolve_us")       # %globaltimer ns -> ~us per layer-call
        fe.observe(KVM, max(0, cur[5] - prev[5]) / d_calls / 1e3, key="copy_us")
    except Exception:  # noqa: BLE001 -- an instrument never takes the server down
        pass


# ---- arena-drop -----------------------------------------------------------------------------------------------------------------------------
AD = "arena-drop"
#: hypothesis (R2): a claim-time drop costs the scheduler thread <= 1 ms (the planning-time rule: every
#: component > 1 ms is an IMPL_GAP); physics unknown (no measured floor of the drop's bookkeeping); a page freed without its L3 copy is HARM
AD_TARGET_MS = 1.0


def _ad_verdict(f, win_s):
    lost = int(f.counters.get("dropped_without_l3", 0))
    need, freed = float(f.counters.get("need", 0.0)), float(f.counters.get("freed", 0.0))
    extra = (f"drops={int(f.seen.get('metric', 0))} need={int(need)} freed={int(freed)} freed_share={freed / need if need else 0.0:.2f} "
             f"on_disk={int(f.counters.get('on_disk', 0))} written_to_l3={int(f.counters.get('written', 0))} dropped_without_l3={lost} "
             f"rewritten_with_l3={int(f.counters.get('rewritten_with_l3', 0))}")
    if lost:
        return "HARM", f"{lost} page(s) left L2 without an L3 copy", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def arena_drop(need: int, freed: int, ms: float, on_disk: int, written: int, dropped_without_l3: int, rewritten_with_l3: int = 0) -> None:
    """arena_pool claim-time drop #1427 (strand 4): one drop's need / freed, its scheduler-thread ms and the L3 states of its candidates."""
    try:
        fe.register(AD, "ms_per_claim_time_drop", AD_TARGET_MS, None, cost="-", physics_src="unknown(no_measured_floor_of_the_drop)",
                    verdict_fn=_ad_verdict)
        fe.observe(AD, float(ms))
        fe.count(AD, "need", int(need))
        fe.count(AD, "freed", int(freed))
        fe.count(AD, "on_disk", int(on_disk))
        fe.count(AD, "written", int(written))
        fe.count(AD, "dropped_without_l3", int(dropped_without_l3))
        if rewritten_with_l3:
            fe.count(AD, "rewritten_with_l3", int(rewritten_with_l3))
    except Exception:  # noqa: BLE001
        pass


# ---- chunk-room -------------------------------------------------------------------------------------------------------------------------------
CR = "chunk-room"
#: hypothesis (formhp-lendrows-1102; 230ak: the lend stood at 11200 MiB for 3 minutes, 270 asks refused "layer 0: 2 host expert(s) found no
#: CPU row", the chunk ran 2816 rows at 1050-1130 tok/s with no decode): a chunk-room ask that wants MORE room is paid in full -- the lent MiB equal the asked
#: MiB (target ratio 1.0), none is refused for want of CPU rows, and the chunk width follows. physics unknown (what the CPU row pool and the VRAM allow).
CR_TARGET = 1.0
CR_REFUSED_ALARM = 3


def _cr_verdict(f, win_s):
    n = int(f.counters.get("asks", 0))
    ref = int(f.counters.get("refused_rows", 0))
    part = int(f.counters.get("partial", 0))
    rows = f.samples.get("rows_idle", [])
    # formhp-v100-standby-1106: the lends that were paid (lent > 0) per minute and the chunk width the room carries (every ask)
    fit = f.samples.get("rows_fit", [])
    lends = int(f.counters.get("lends", 0))
    extra = (f"asks={n} refused_no_cpu_row={ref} partial={part} lent_mib={fe.fmt(float(f.counters.get('lent_mib', 0.0)))} "
             f"asked_mib={fe.fmt(float(f.counters.get('asked_mib', 0.0)))} rows_idle_p50={fe.fmt(fe.pct(rows, 0.5))} rows_idle_n={len(rows)} "
             f"lends={lends} lends_per_min={fe.fmt(lends * 60.0 / win_s if win_s and win_s > 0 else float(lends))} "
             f"rows_fit_p50={fe.fmt(fe.pct(fit, 0.5))} rows_fit_n={len(fit)}")
    if ref >= CR_REFUSED_ALARM:
        return "IMPL_GAP", f"{ref} of {n} room asks refused for want of CPU rows (the lend stalls below what was asked)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def chunk_room(asked_mib: int, lent_mib: int, refused_rows: bool, rows_fit: int, decode_live) -> None:
    """formhp_chunk_fit.room, once per changed decision that asked for MORE room: ``asked_mib`` / ``lent_mib`` (0 = refused), ``refused_rows`` = the refusal
    names a missing CPU row, ``rows_fit`` = the width the room carries, ``decode_live`` False = no decode runs (the width then has nothing to wait for)."""
    try:
        fe.register(CR, "room_lent_over_asked", CR_TARGET, None, cost="the_host_slots_the_lend_takes", lower_is_better=False,
                    physics_src="none derived: the CPU row pool and the VRAM the lend may take", verdict_fn=_cr_verdict)
        fe.count(CR, "asks")
        fe.count(CR, "asked_mib", float(asked_mib))
        fe.count(CR, "lent_mib", float(lent_mib))
        fe.observe(CR, min(1.0, float(lent_mib) / float(asked_mib)) if asked_mib > 0 else 1.0)
        if 0 < lent_mib < asked_mib:
            fe.count(CR, "partial")
        if lent_mib > 0:
            fe.count(CR, "lends")
        fe.observe(CR, float(rows_fit), key="rows_fit")
        if refused_rows:
            fe.count(CR, "refused_rows")
        if decode_live is False:
            fe.observe(CR, float(rows_fit), key="rows_idle")
    except Exception:  # noqa: BLE001
        pass


# ---- attn-stage-compact ----------------------------------------------------------------------------------------------------------------------
ASC = "attn-stage-compact"
#: hypothesis (formhp-attnstage-compact-1103; 230ap2: the attention break of a 62-238 token pass took ~25 ms per QSA layer at a ~525k cached prefix and ~6 ms
#: at ~130k = the whole sequence's K/V staged from the pinned host copy per layer and chunk, seq x 1 KiB over the uplink): a chunk stages only the cells its top-k
#: indices name. metric = UPLINK cells over sequence cells per round (formhp-attncompact-always-1103: the named cells of the compact calls + the whole sequences of
#: the calls staged whole, over every call's sequence; 1.0 = the whole sequence, as before; the buffer share stands in while a device count is unresolved),
#: target 0.5; the kernel output is bit-identical (same values, same order). physics = |R| x 1 KiB / the ~25 GB/s uplink per layer plus the kernel; IMPL_GAP
#: when an ELIGIBLE pass (review F3: width known, switch on, booking covers it -- the old ``2 m c <= n`` gate is gone, the buffer min(n, m c) never decides
#: the uplink) with a prefix of 64k cells or more staged the whole sequence; NO_EFFECT when no call of the window was eligible at all.
ASC_TARGET = 0.5
ASC_LONG_PREFIX = 65536


def _p50(f, key):
    """The p50 of a component, ``-`` when no sample of it resolved in the window (never a zero that reads as a measurement)."""
    v = f.samples.get(key, [])
    return fe.fmt(fe.pct(v, 0.5)) if v else "-"


def _asc_verdict(f, win_s):
    calls = int(f.counters.get("calls", 0))
    cmp_calls = int(f.counters.get("compact_calls", 0))
    elig = int(f.counters.get("eligible", 0))
    long_full = int(f.counters.get("long_full", 0))
    extra = (f"calls={calls} eligible={elig} compact_calls={cmp_calls} long_prefix_full={long_full} "
             f"prefix_p50={fe.fmt(fe.pct(f.samples.get('prefix', []), 0.5))} "
             f"uniq_over_n_p50={fe.fmt(fe.pct(f.samples.get('uniq_over_n', []), 0.5))} stage_host_ms_p50={fe.fmt(fe.pct(f.samples.get('stage_host_ms', []), 0.5))} "
             f"stage_card_ms_p50={fe.fmt(fe.pct(f.samples.get('stage_card_ms', []), 0.5))} launch_host_ms_p50={fe.fmt(fe.pct(f.samples.get('launch_host_ms', []), 0.5))} "
             # formhp-p1instr-1103 (1-I): U/n and the compaction's card ms per lane set (ge = m x c >= n, a big chunk K4; lt = m x c < n, a short turn K3)
             f"cmp_calls_ge={int(f.counters.get('cmp_calls_ge', 0))} cmp_calls_lt={int(f.counters.get('cmp_calls_lt', 0))} "
             f"uniq_over_n_ge_p50={_p50(f, 'uniq_over_n_ge')} uniq_over_n_lt_p50={_p50(f, 'uniq_over_n_lt')} "
             # compact_ms_sum_* = the SUM over a round's resolved compaction calls (every QSA layer and sequence of the round), compact_ms_call_* = ms per resolved call
             f"compact_ms_sum_ge_p50={_p50(f, 'compact_ms_ge')} compact_ms_sum_lt_p50={_p50(f, 'compact_ms_lt')} "
             f"compact_ms_call_ge_p50={_p50(f, 'compact_ms_call_ge')} compact_ms_call_lt_p50={_p50(f, 'compact_ms_call_lt')} "
             f"scratch_mib_p50={_p50(f, 'scratch_mib')}")
    if calls and elig == 0:
        return "NO_EFFECT", f"none of the {calls} staged call(s) could compact (the width was unknown, the switch off, or the pass's booking did not cover it)", extra
    if long_full > 0 and cmp_calls == 0:
        return "IMPL_GAP", f"{long_full} round(s) staged the whole sequence for a prefix of {ASC_LONG_PREFIX} cells or more although the gate held and none compacted", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def attn_stage_compact(calls: int, compact_calls: int, cmp_n: int, cmp_buf: int, uniq_over_n: float, prefix: int, stage_host_ms: float, launch_host_ms: float,
                       stage_card_ms: float, eligible: int = -1, uplink_over_seq: float = -1.0, calls_ge: int = 0, calls_lt: int = 0,
                       uniq_over_n_ge: float = -1.0, uniq_over_n_lt: float = -1.0, compact_ms_ge: float = -1.0, compact_ms_lt: float = -1.0,
                       scratch_mib: int = 0, compact_ms_call_ge: float = -1.0, compact_ms_call_lt: float = -1.0) -> None:
    """Once per round that ran a staged extend (``formhp_kvstream.take_attn_stage``): the staged fraction and the staging / launch ms per call.
    Review F3: the verdict rests on the ELIGIBLE calls only -- those ``stage_plan`` allowed to compact (width known, switch on,
    the pass's booking covers it; formhp-attncompact-always-1103 dropped the old ``2 m c <= n``); ``uplink_over_seq`` = the round's uplink cells over its
    sequence cells (-1 = a device count unresolved: the buffer share instead); ``eligible`` is their count from ``note_attn_stage`` (-1 = not counted: judge on all calls, the pre-F3 reading). A round
    without eligible calls observes nothing (compaction correctly stayed off -- judging its 1.0 against 0.5 would be a false IMPL_GAP); with no
    eligible call in the window at all the verdict is NO_EFFECT (the framework's no-data word, feature_effect.VERDICTS)."""
    if calls <= 0:
        return
    try:
        fe.register(ASC, "staged_over_seq", ASC_TARGET, None, cost="a_device_sort_cumsum_scatter_per_layer", lower_is_better=True,
                    physics_src="the unique cells x 1 KiB over the host uplink, per QSA layer and chunk", verdict_fn=_asc_verdict)
        fe.count(ASC, "calls", float(calls))
        fe.count(ASC, "compact_calls", float(compact_calls))
        elig = calls if eligible < 0 else max(0, int(eligible))
        fe.count(ASC, "eligible", float(elig))
        if elig == 0:
            return
        # formhp-attncompact-always-1103: the metric is the UPLINK share -- cells that crossed it over the sequence cells (the compact buffer is a VRAM bound whose
        # -1 lanes read nothing); the buffer share only while a count is still unresolved (an upper bound of the uplink share)
        if uplink_over_seq >= 0.0:
            fe.observe(ASC, float(uplink_over_seq))
        else:
            fe.observe(ASC, (float(cmp_buf) / float(cmp_n)) if (compact_calls > 0 and cmp_n > 0) else 1.0)
        fe.observe(ASC, float(prefix), key="prefix")
        fe.observe(ASC, stage_host_ms / calls, key="stage_host_ms")
        fe.observe(ASC, launch_host_ms / calls, key="launch_host_ms")
        if stage_card_ms >= 0.0:
            fe.observe(ASC, stage_card_ms / calls, key="stage_card_ms")
        if uniq_over_n >= 0.0:
            fe.observe(ASC, float(uniq_over_n), key="uniq_over_n")
        if compact_calls == 0 and prefix >= ASC_LONG_PREFIX:
            fe.count(ASC, "long_full")
        # formhp-p1instr-1103 (1-I): one observation per lane set that ran this round
        fe.count(ASC, "cmp_calls_ge", float(calls_ge))
        fe.count(ASC, "cmp_calls_lt", float(calls_lt))
        if uniq_over_n_ge >= 0.0:
            fe.observe(ASC, float(uniq_over_n_ge), key="uniq_over_n_ge")
        if uniq_over_n_lt >= 0.0:
            fe.observe(ASC, float(uniq_over_n_lt), key="uniq_over_n_lt")
        if compact_ms_ge >= 0.0:
            fe.observe(ASC, float(compact_ms_ge), key="compact_ms_ge")
        if compact_ms_lt >= 0.0:
            fe.observe(ASC, float(compact_ms_lt), key="compact_ms_lt")
        if compact_ms_call_ge >= 0.0:
            fe.observe(ASC, float(compact_ms_call_ge), key="compact_ms_call_ge")
        if compact_ms_call_lt >= 0.0:
            fe.observe(ASC, float(compact_ms_call_lt), key="compact_ms_call_lt")
        if compact_calls > 0:
            fe.observe(ASC, float(scratch_mib), key="scratch_mib")
    except Exception:  # noqa: BLE001
        pass


# ---- kv-stage-buffer (formhp-stagepersist-1103, 1a) -------------------------------------------------------------------------------------------
KSB = "kv-stage-buffer"
#: hypothesis (formhp-stagepersist-1103; boot 230av PFPOOL PASS ``creep_mib`` 463-470 MiB per pass at a 471k prefix = ctx x 1024 B: the staged extend's two ``torch.empty((n, row_bytes))``
#: per sequence, layer and chunk cut a new segment in the kept pass pool every chunk): ONE K/V pair per prompt, allocated once for the END length (Basalt take_stage), re-used by
#: every layer and chunk. metric = the kept pool's CREEP in MiB of the last pool pass at the same width (read once per new pool pass), target 0. physics = ctx x 1024 B per pass (the
#: creep the per-call buffers cut) -- 0 with a persistent buffer. cost = the pad: capacity - the cells the call stages (``pad_mib``: the end-length buffer is held from the prompt's first
#: staged chunk, the price books it at that size). IMPL_GAP verdicts: a round with fallbacks and no buffer (the feature never ran: unknown end length / busy / capture / failed allocation).
KSB_TARGET_MIB = 0.0


def _ksb_verdict(f, win_s):
    allocs = int(f.counters.get("allocs", 0))
    fb = int(f.counters.get("fallbacks", 0))
    gaps = int(f.counters.get("bound_gaps", 0))
    unb = int(f.counters.get("unbooked", 0))
    extra = (f"allocs={allocs} fallbacks={fb} remakes_in_prompt={int(f.counters.get('remakes', 0))} grows={int(f.counters.get('grows', 0))} bound_gaps={gaps} unbooked={unb} "
             f"cap_mib_p50={fe.fmt(fe.pct(f.samples.get('cap_mib', []), 0.5))} "
             f"pad_mib_p50={fe.fmt(fe.pct(f.samples.get('pad_mib', []), 0.5))} pad_mib_max={fe.fmt(max(f.samples.get('pad_mib', [0.0])))}")
    if allocs == 0 and fb > 0:
        return "NO_EFFECT", f"no persistent buffer ran: {fb} per-call fallback(s) (see the FORMHP-KVSTREAM stage-buffer per-call fallback lines for the reason)", extra
    if unb > 0:
        return "IMPL_GAP", f"{unb} buffer(s) were made although the pass was priced with a live holder's capacity credited (UNBOOKED lines name them): the credit's condition failed", extra
    if gaps > 0:
        return "IMPL_GAP", f"{gaps} buffer(s) were made again because the end length did not bound the chunk (reason n-over-capacity)", extra
    if not f.samples.get("metric"):
        return "NO_EFFECT", "no pool pass in the window (no creep reading)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def kv_stage_buffer(allocs: int, fallbacks: int, cap_mib: float, pad_mib: float, creep_mib: float, bound_gaps: int = 0, remakes: int = 0, unbooked: int = 0,
                    grows: int = 0) -> None:
    """Once per round that ran a staged extend (``formhp_kvstream.take_attn_stage``): buffers made, per-call fallbacks, the held capacity and its pad over the staged cells;
    ``creep_mib`` = the kept pool's creep of the last pool pass (< 0 = no new pool pass since the last reading); ``bound_gaps`` = buffers re-made because the end length did not
    bound the chunk, ``remakes`` = re-made within a prompt after a free, ``unbooked`` = made under a credit, ``grows`` = made again for a longer prompt / another stream."""
    try:
        fe.register(KSB, "pfpool_creep_mib_per_pass", KSB_TARGET_MIB, 0.0, cost="pad_mib_end_length_buffer_held_from_the_first_staged_chunk", lower_is_better=True,
                    physics_src="ctx x 1024 B per pass is what the per-call buffers cut; 0 with one buffer per prompt", verdict_fn=_ksb_verdict)
        fe.count(KSB, "allocs", float(allocs))
        fe.count(KSB, "fallbacks", float(fallbacks))
        fe.count(KSB, "bound_gaps", float(bound_gaps))
        fe.count(KSB, "remakes", float(remakes))
        fe.count(KSB, "unbooked", float(unbooked))
        fe.count(KSB, "grows", float(grows))
        if cap_mib > 0:
            fe.observe(KSB, float(cap_mib), key="cap_mib")
            fe.observe(KSB, float(pad_mib), key="pad_mib")
        if creep_mib >= 0.0:
            fe.observe(KSB, float(creep_mib))
    except Exception:  # noqa: BLE001
        pass


# ---- peer-vram-fit / peer-vram-trim ----------------------------------------------------------------------------------------------------------
PVF = "peer-vram-fit"
PVT = "peer-vram-trim"
#: peer-vram-fit hypothesis (formhp-peervram-1102 v2; 230ai peers TP1/TP2 at 3-13 MiB free, 230ag 152 peer NEAR-OOM lines): the chunk fit prices the peer
#: cards (measured line a + b x rows, the plan's geometry model until measured) and the binding card cuts the width, so no peer card's peak-aware free
#: falls under the HARD line -- metric = the lowest peer free MiB of the observation, target = the hard line 400 (the floor), while the chunk WIDTH is
#: planned to the 1-GB plan line (soft at runtime; counted as under_plan_line, ``hard_fallback`` = decisions where the plan line gave < 1 page). physics unknown (the card's free bytes at rest are booked experts + runtime). HARM = a NEAR-OOM evaluation on a peer in the window.
PV_HARD_MIB = 400.0
PV_PLAN_MIB = 1024.0
#: peer-vram-trim hypothesis: a trim (empty_cache = cudaFree = a device sync on the peer) takes at most one decode round, 50 ms, and is rare
PVT_TARGET_MS = 50.0
#: formhp-peerroom-1104: per peer card, any number of them (was {1, 2}: a third peer's KeyError swallowed the whole line -- the rule 02.11. N partner cards)
_PV_LAST = {"near": collections.defaultdict(float), "trims": collections.defaultdict(float), "trim_mib": collections.defaultdict(float)}


def _pvf_cards(f) -> list:
    """formhp-peerroom-1104: the peer cards the window saw (keys a<card>), at least 1 and 2 (the line's fields stay where they were)."""
    seen = {int(k[1:]) for k in f.samples if k[:1] == "a" and k[1:].isdigit()}
    return sorted(seen | {1, 2})


def _pvf_verdict(f, win_s):
    mins = f.samples.get("metric", [])
    near = int(f.counters.get("near_oom", 0))
    cards = _pvf_cards(f)
    bind = {c: int(f.counters.get("bind_peer%d" % c, 0)) for c in cards}
    ab = " ".join(f"a_p50_peer{c}={fe.fmt(fe.pct(f.samples.get('a%d' % c, []), 0.5))} b_p50_peer{c}={fe.fmt(fe.pct(f.samples.get('b%d' % c, []), 0.5))}"
                  for c in cards)
    ratio = " ".join(f"seed_over_measured_peer{c}={fe.fmt(max(f.samples.get('ratio%d' % c, [0.0]) or [0.0]))}" for c in cards)
    extra = (f"near_oom_delta={near} " + " ".join(f"bind_peer{c}={bind[c]}" for c in cards) + f" unbound={int(f.counters.get('unbound', 0))} "
             f"model_priced={int(f.counters.get('model_priced', 0))} one_page={int(f.counters.get('one_page', 0))} {ab} "
             f"under_plan_line={int(f.counters.get('under_plan_line', 0))} hard_fallback={int(f.counters.get('hard_fallback', 0))} {ratio} "
             f"width_p50={fe.fmt(fe.pct(f.samples.get('width', []), 0.5))}")
    if near > 0:
        return "HARM", f"{near} NEAR-OOM evaluation(s) on a peer card (free at the peak < {PV_HARD_MIB:.0f} MiB: the card dies physically)", extra
    if not mins:
        return "NO_EFFECT", "no peer card published its free bytes in the window", extra
    if min(mins) < PV_HARD_MIB:
        return "IMPL_GAP", f"lowest peer free {min(mins):.0f} MiB < hard line {PV_HARD_MIB:.0f}", extra
    return "OK", f"lowest peer free {min(mins):.0f} MiB >= hard line {PV_HARD_MIB:.0f}, no NEAR-OOM", extra


def peer_vram_fit(rows, binding_card: int) -> None:
    """``formhp_peer_vram.cap_rows`` (host, once per chunk decision): ``rows`` = [(card, view, source, a, b, width, budget, line name, seed/measured
    ratio)] of the peer cards that
    published free bytes, ``binding_card`` = the peer that cut the width (0 = none). Nothing published = no line."""
    if not rows:
        return
    try:
        fe.register(PVF, "peer_min_free_mib", PV_HARD_MIB, None, cost="chunk_width_cut_by_the_binding_peer_card", lower_is_better=False,
                    physics_src="none derived: the card's free bytes at rest (booked experts + runtime) are not derivable here", verdict_fn=_pvf_verdict)
        fe.count(PVF, "decisions")
        for card, v, src, a, b, width, _budget, line_name, ratio in rows:
            mn = v["lastmin"] if v["lastmin"] > 0 else v["free"]
            fe.observe(PVF, float(mn))
            fe.observe(PVF, float(a), key="a%d" % card)
            fe.observe(PVF, float(b), key="b%d" % card)
            fe.observe(PVF, float(width), key="width")
            if mn < PV_PLAN_MIB:
                fe.count(PVF, "under_plan_line")
            if src != "measured":
                fe.count(PVF, "model_priced")                      # priced by the SEED (formhp_plan, computed not measured)
            if line_name.startswith("HARD"):
                fe.count(PVF, "hard_fallback")
            if ratio > 0:
                fe.observe(PVF, float(ratio), key="ratio%d" % card)
            if v.get("short"):
                fe.count(PVF, "one_page")
            d = v["near"] - _PV_LAST["near"][card]
            if d > 0:
                fe.count(PVF, "near_oom", d)
            _PV_LAST["near"][card] = v["near"]
        fe.count(PVF, "bind_peer%d" % binding_card if int(binding_card) > 0 else "unbound")
    except Exception:  # noqa: BLE001
        pass


def _pvt_verdict(f, win_s):
    ms = f.samples.get("metric", [])
    extra = (f"trims={int(f.counters.get('trims', 0))} returned_mib={int(f.counters.get('trim_mib', 0))} trim_ms_max={fe.fmt(max(ms) if ms else 0.0)} "
             f"trim_ms_p90={fe.fmt(fe.pct(ms, 0.9))} per_min={fe.fmt(60.0 * int(f.counters.get('trims', 0)) / max(1.0, win_s))}")
    if not ms:
        return "OK", "no peer trim in the window (the cache stayed above the trim line)", extra
    p90 = fe.pct(ms, 0.9)
    if p90 > PVT_TARGET_MS:
        return "IMPL_GAP", f"trim p90 {p90:.0f} ms > {PVT_TARGET_MS:.0f} ms (the cudaFree device sync stalls the peer past a decode round)", extra
    return "OK", f"trim p90 {p90:.0f} ms <= {PVT_TARGET_MS:.0f} ms", extra


def peer_vram_trim(views) -> None:
    """Per chunk decision: the peers' trim counters from the board (deltas) and the last trim's ms."""
    try:
        for card, v in views:
            d = v["trims"] - _PV_LAST["trims"][card]
            if d > 0:
                fe.register(PVT, "peer_trim_ms", PVT_TARGET_MS, None, cost="a_device_sync_on_the_peer_at_round_start", lower_is_better=True,
                            physics_src="none derived: cudaFree of the cached segments", verdict_fn=_pvt_verdict)
                fe.count(PVT, "trims", d)
                fe.count(PVT, "trim_mib", max(0.0, v["trim_mib"] - _PV_LAST["trim_mib"][card]))
                fe.observe(PVT, float(v["trim_ms"]))
            _PV_LAST["trims"][card] = v["trims"]
            _PV_LAST["trim_mib"][card] = v["trim_mib"]
    except Exception:  # noqa: BLE001
        pass


# ---- formhp-paketr-1103 (package R) ----------------------------------------------------------------
CP = "chunk-probe"
#: hypothesis (5a): CHUNK-FIT books per row what the pass took (max(tensors, reserved growth)), not the cache it started with -- the booked MiB/row of
#: a sample is at most the fresh pool's measured line (0.78-0.90 MiB/row in 230av / ..._124411; the old basis read 1.45-1.80). Physics DERIVED per
#: pass: the pass's tensors per row (allocated growth / rows) -- no booking below them can hold the pass
CP_TARGET = 0.90


def _cp_physics(f, win_s) -> Tuple[Optional[float], str]:
    t = f.samples.get("tensors", [])
    return (fe.pct(t, 0.5) if t else None), "tensors_mib_per_row_p50:no_booking_below_the_pass's_own_tensors"


def _cp_verdict(f, win_s):
    n = int(f.counters.get("passes", 0))
    blocked = int(f.counters.get("blocked", 0))
    under = int(f.counters.get("under_tensors", 0))
    surcharge = int(f.counters.get("reserved_growth_decided", 0))
    old = f.samples.get("old", [])
    extra = (f"passes={n} blocked={blocked} reserved_growth_decided={surcharge} under_tensors={under} "
             f"old_basis_mib_per_row_p50={fe.fmt(fe.pct(old, 0.5) if old else 0.0)}")
    if under:
        return "HARM", f"{under} sample(s) booked below the pass's own tensors (formb54 direction)", extra
    if n and blocked == n:
        return "NO_EFFECT", "every pass kept the old basis (switch off / no reserved base)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def chunk_probe(rows: int, probe: int, old: int, tensors: int, grown: int, blocked: bool) -> None:
    """formhp_chunk_fit._collect (package R 5a): one measured pass -- ``probe`` = the clean sample, ``old`` = the old basis, both bytes."""
    try:
        fe.register(CP, "booked_mib_per_row_of_the_sample", CP_TARGET, None, cost="-", lower_is_better=True,
                    physics_src="tensors_per_row", verdict_fn=_cp_verdict, physics_fn=_cp_physics)
        r = max(1, int(rows))
        fe.count(CP, "passes")
        if blocked:
            fe.count(CP, "blocked")
            return
        fe.observe(CP, float(probe) / (1 << 20) / r)
        fe.observe(CP, float(tensors) / (1 << 20) / r, key="tensors")
        fe.observe(CP, float(old) / (1 << 20) / r, key="old")
        if int(grown) > int(tensors):
            fe.count(CP, "reserved_growth_decided")
        if int(probe) < int(tensors):
            fe.count(CP, "under_tensors")
    except Exception:  # noqa: BLE001
        pass


PC = "pool-credit-usable"
#: hypothesis (package R, "zersplitterter Cache zaehlt nicht"): a pass that runs inside the kept pool was credited only what it could take -- it
#: never grows the pool (creep 0 MiB). Physics 0 (DERIVED: a credit an allocation really gets needs no new segment). PRICE (review SOLL 3, measured
#: per CHUNK-FIT decision): ``narrowed`` = decisions whose width with HEAD's credit (every free byte) would have been wider, ``rows_lost`` = the rows
#: they gave up -- Soll 0 for every pass the lend's own measurement shows honest
PC_TARGET = 0.0


def _pc_verdict(f, win_s):
    n = int(f.counters.get("kept_passes", 0))
    crept = int(f.counters.get("crept", 0))
    dec = int(f.counters.get("decisions", 0))
    nar = int(f.counters.get("narrowed", 0))
    lost = int(f.counters.get("rows_lost", 0))
    extra = (f"kept_passes={n} crept={crept} free_mib_p50={fe.fmt(fe.pct(f.samples.get('free', []), 0.5))} decisions={dec} narrowed={nar} "
             f"rows_lost={lost} rows_kept={int(f.counters.get('rows', 0))} off={int(f.counters.get('off', 0))}")
    if not n and not dec:
        return "NO_EFFECT", "no pass inside a kept pool in the window", extra
    if not n:
        return "NO_EFFECT", f"{dec} decisions, no pass ran inside a kept pool yet", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _pc_register():
    fe.register(PC, "creep_mib_per_kept_pool_pass", PC_TARGET, 0.0, cost="rows_lost_against_HEAD's_credit", lower_is_better=True,
                physics_src="0=a_credit_an_allocation_gets_needs_no_new_segment", verdict_fn=_pc_verdict)


def pool_credit(creep: int, free: int, on: bool) -> None:
    """formhp_pfpool.pass_scope (package R): a pass that ran inside the kept pool -- its creep (bytes) and the kept pool's free bytes at its decision."""
    try:
        _pc_register()
        fe.count(PC, "kept_passes")
        if not on:
            fe.count(PC, "off")
        if int(creep) > 0:
            fe.count(PC, "crept")
        fe.observe(PC, float(creep) / (1 << 20))
        fe.observe(PC, float(free) / (1 << 20), key="free")
    except Exception:  # noqa: BLE001
        pass


def pool_credit_decision(rows: int, rows_head: int) -> None:
    """formhp_chunk_fit.decide (package R, review SOLL 3): the width this decision priced with the usable credit against the width HEAD's credit gave."""
    try:
        _pc_register()
        fe.count(PC, "decisions")
        fe.count(PC, "rows", float(max(0, int(rows))))
        if int(rows_head) > int(rows):
            fe.count(PC, "narrowed")
            fe.count(PC, "rows_lost", float(int(rows_head) - int(rows)))
    except Exception:  # noqa: BLE001
        pass


LD = "ledger-delta"
#: hypothesis (package R 1c): with the measured cache rest booked, the host ledger's |used - booked| stays below 256 MiB (the Kernsatz line); NEAR-OOM
#: = 0. Physics 0 (DERIVED: every byte the card holds is a post, a scope or the measured cache)
LD_TARGET = 256.0


def _ld_verdict(f, win_s):
    near = int(f.counters.get("near_oom", 0))
    n = int(f.counters.get("evals", 0))
    wo = f.samples.get("without", [])
    extra = (f"evals={n} near_oom={near} cache_rest_mib_p50={fe.fmt(fe.pct(f.samples.get('rest', []), 0.5))} "
             f"abs_delta_without_rest_p90={fe.fmt(fe.pct(wo, 0.9) if wo else 0.0)} off={int(f.counters.get('off', 0))}")
    if near:
        return "HARM", f"{near} evaluation(s) under the near-OOM line", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def ledger_delta(delta_mib: float, rest_mib: float, near_oom: bool, on: bool) -> None:
    """formhp_vram_ledger._evaluate on the host card (package R 1c): one evaluation's delta (used - booked, MiB) with the cache rest booked."""
    try:
        fe.register(LD, "abs_ledger_delta_mib", LD_TARGET, 0.0, cost="-", lower_is_better=True,
                    physics_src="0=every_byte_is_a_post_a_scope_or_the_measured_cache", verdict_fn=_ld_verdict)
        fe.count(LD, "evals")
        if not on:
            fe.count(LD, "off")
        if near_oom:
            fe.count(LD, "near_oom")
        fe.observe(LD, abs(float(delta_mib)))
        fe.observe(LD, float(rest_mib), key="rest")
        fe.observe(LD, abs(float(delta_mib) + float(rest_mib)), key="without")
    except Exception:  # noqa: BLE001
        pass


# ---- formhp-paket-s-1103: room hold beside decoding seats ---------------------------------------------------------------------------------------
RH = "room-hold"
#: hypothesis (Paket S1): beside decoding seats a lent room is held over the turn gaps while the measured break-even says so -- no give-back, no fill
#: of those rows, no re-lend at the next turn. VERDICT on the NET (review S F4): kept holds x the measured re-lend cost (room_cost_ms at the hold's
#: end) minus the price, the decode's measured extra cold share x every hold's time (an aged release is pure price). Net <= 0 = IMPL_GAP. The fill
#: traffic avoided (GiB/min) is an UPPER bound (held - want before the keep arithmetic, review F6) and named, not judged; the plan's fill target
#: (-80 % of 22.6 GiB/min) is taken off the measured KVELASTIC fill lines of the boot.
RH_TARGET, RH_PHYSICS = 0.0, None


def _rh_verdict(f, win_s):
    holds = int(f.counters.get("holds", 0))
    kept = int(f.counters.get("kept", 0))
    rel = int(f.counters.get("released", 0))
    kept_mib = float(f.counters.get("kept_mib", 0.0))
    cost = float(f.counters.get("cold_cost_ms", 0.0))
    saved = float(f.counters.get("relend_saved_ms", 0.0))
    hold_ms = float(f.counters.get("hold_ms", 0.0))
    mins = max(1.0, float(win_s) / 60.0)
    net = saved - cost
    extra = (f"holds={holds} kept={kept} released={rel} net_ms={net:.0f} relend_saved_ms={saved:.0f} decode_cold_cost_ms={cost:.0f} "
             f"hold_s={hold_ms / 1000.0:.1f} fill_avoided_upper_gib_per_min={kept_mib / 1024.0 / mins:.2f} "
             f"(net = kept holds x measured re-lend ms - decode cold share x hold ms; fill avoided is an upper bound)")
    if not holds and not kept and not rel:
        return "NO_EFFECT", "no hold in the window (unmeasured, switch off, stale re-lend cost, or gaps beyond the break-even)", extra
    if net <= 0.0:
        return "IMPL_GAP", f"holding cost {cost:.0f} ms of decode cold >= the {saved:.0f} ms of re-lends it saved", extra
    return "OK", f"net {net:.0f} ms saved (re-lends {saved:.0f} - decode cold {cost:.0f})", extra


def _rh_reg():
    fe.register(RH, "net_ms_saved_by_holds", RH_TARGET, RH_PHYSICS, cost="decode_cold_share_x_hold_time", lower_is_better=False,
                physics_src="none_derived", verdict_fn=_rh_verdict)


def room_hold_start(kept_bytes: int) -> None:
    """formhp_chunk_fit.ChunkFit._hold_beside (Paket S1): a hold starts -- the bytes a give-back would at most have handed to FILL (upper bound)."""
    try:
        _rh_reg()
        fe.count(RH, "holds")
        fe.count(RH, "kept_mib", float(kept_bytes) / (1 << 20))
    except Exception:  # noqa: BLE001
        pass


def room_hold_end(hold_ms: float, cold_frac: float, released: bool, relend_ms: float = 0.0) -> None:
    """A hold ends -- kept (a room need came: one re-lend of ``relend_ms`` saved) or released (aged / another give-back: no saving) -- with its
    decode cold price."""
    try:
        _rh_reg()
        c = float(hold_ms) * float(cold_frac)
        fe.count(RH, "hold_ms", float(hold_ms))
        fe.count(RH, "cold_cost_ms", c)
        if released:
            fe.count(RH, "released")
            fe.observe(RH, -c)
        else:
            fe.count(RH, "kept")
            fe.count(RH, "relend_saved_ms", float(relend_ms))
            fe.observe(RH, float(relend_ms) - c)
    except Exception:  # noqa: BLE001
        pass


# ---- prefill-room-longrest (formhp_chunk_fit long-rest room, formhp-paket-p-1104) ------------------------------------------------------------
LR = "prefill-room-longrest"
#: hypothesis (formhp-paket-p-1104; 230bj: a 22988-row rest beside 4-5 decoding seats ran as 2560-row passes at 1635-1895 tok/s,
#: the room capped at ~3 GiB while 12.5 GiB of experts sat on the 5090): a long uncached rest runs at the width its priced chunk needs, the room
#: standing until prefill-done. metric = prefill tok/s per pass INSIDE an episode (tokens / forward wall, FORMHP-PREFILLCLOCK), target 5000 (user
#: goal); physics = the measured wide-pass line's tok/s at the widths the episodes ran (a + b x rows); the cycle rate (tokens over
#: the episode's wall, decode turns included) and the base (passes >= ROOM_MIN_ROWS outside an episode) beside it. Price: the decode's extra cold
#: share over the episode (cold lookups per decode round against the no-room rounds), the demoted MiB (the lent rows; no D2H where the room RAM copy
#: covers them) and the refill over the uplink (lent MiB / uplink GB/s). HARM = the episode passes run no faster than the base passes; IMPL_GAP = the
#: per-pass rate stays below 75 % of its own line's soll (the implementation, not the physics, leaves rate on the table).
LR_TARGET = 5000.0
LR_SOLL_FRAC = 0.75


def _lr_physics(f, win_s):
    s = f.samples.get("soll_tok_s", [])
    if not s:
        return None, "wide-pass line not measured"
    return fe.pct(s, 0.5), "measured wide-pass line a+b*rows at the episodes' widths (p50)"


def _lr_verdict(f, win_s):
    eps = int(f.counters.get("episodes", 0))
    m = f.samples.get("metric", [])
    base = f.samples.get("base_tok_s", [])
    soll = f.samples.get("soll_tok_s", [])
    cyc = f.samples.get("cycle_tok_s", [])
    cold = f.samples.get("extra_cold", [])
    extra = (f"episodes={eps} passes={int(f.counters.get('passes', 0))} tokens={int(f.counters.get('tokens', 0))} "
             f"pass_tok_s_p50={fe.fmt(fe.pct(m, 0.5))} cycle_tok_s_p50={fe.fmt(fe.pct(cyc, 0.5))} base_pass_tok_s_p50={fe.fmt(fe.pct(base, 0.5))} "
             f"base_n={len(base)} soll_tok_s_p50={fe.fmt(fe.pct(soll, 0.5))} old_gates_tok_s_p50={fe.fmt(fe.pct(f.samples.get('old_tok_s', []), 0.5))} "
             f"width_p50={fe.fmt(fe.pct(f.samples.get('width', []), 0.5))} width_old_p50={fe.fmt(fe.pct(f.samples.get('width_old', []), 0.5))} "
             f"price_demoted_mib={fe.fmt(float(f.counters.get('lent_mib', 0.0)))} price_refill_ms={fe.fmt(float(f.counters.get('refill_ms', 0.0)))} "
             f"price_decode_rounds={int(f.counters.get('dec_rounds', 0))} price_decode_extra_cold_p50={fe.fmt(fe.pct(cold, 0.5))} "
             f"(extra cold = cold lookups per decode round in the episode / the no-room rounds - 1; refill = lent MiB over the uplink)")
    if not eps and not m:
        return "NO_EFFECT", "no long-rest episode in the window", extra
    if m and len(base) >= 3 and fe.pct(m, 0.5) <= fe.pct(base, 0.5):
        return "HARM", f"episode passes {fe.fmt(fe.pct(m, 0.5))} tok/s <= base passes {fe.fmt(fe.pct(base, 0.5))}", extra
    if m and soll and fe.pct(m, 0.5) < LR_SOLL_FRAC * fe.pct(soll, 0.5):
        return "IMPL_GAP", f"pass rate {fe.fmt(fe.pct(m, 0.5))} < {LR_SOLL_FRAC:g} x soll {fe.fmt(fe.pct(soll, 0.5))}", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _lr_reg():
    fe.register(LR, "prefill_tok_s_per_pass_in_episode", LR_TARGET, None, cost="decode_extra_cold_share+demoted_mib+uplink_refill_ms",
                lower_is_better=False, physics_src="wide_pass_line", verdict_fn=_lr_verdict, physics_fn=_lr_physics)


def longrest_pass(tokens: int, wall_ms: float, in_episode: bool) -> None:
    """formhp_chunk_fit._longrest_note_pass: one prefill pass -- inside an episode the metric, outside (>= ROOM_MIN_ROWS) the base."""
    try:
        if float(wall_ms) <= 0.0 or int(tokens) <= 0:
            return
        _lr_reg()
        tps = float(tokens) * 1000.0 / float(wall_ms)
        if in_episode:
            fe.observe(LR, tps)
            fe.count(LR, "passes")
            fe.count(LR, "tokens", float(tokens))
        else:
            fe.observe(LR, tps, key="base_tok_s")
    except Exception:  # noqa: BLE001
        pass


def longrest_episode(passes: int, tokens: int, wall_ms: float, dur_ms: float, lent_mib: int, refill_ms: float, dec_rounds: int, cold_per_round: float,
                     free_cold: float, soll_tok_s: Optional[float], old_tok_s: Optional[float], width: int, width_old: int,
                     floor_slots: Optional[int] = None, floor_pred_extra: Optional[float] = None) -> None:
    """formhp_chunk_fit._longrest_end: one episode -- the cycle rate, the soll at its width, the price (demoted MiB, refill, decode cold)."""
    try:
        _lr_reg()
        fe.count(LR, "episodes")
        fe.count(LR, "lent_mib", float(lent_mib))
        fe.count(LR, "refill_ms", float(refill_ms))
        fe.count(LR, "dec_rounds", float(dec_rounds))
        if dur_ms > 0 and tokens > 0:
            fe.observe(LR, float(tokens) * 1000.0 / float(dur_ms), key="cycle_tok_s")
        if soll_tok_s is not None:
            fe.observe(LR, float(soll_tok_s), key="soll_tok_s")
        if old_tok_s is not None:
            fe.observe(LR, float(old_tok_s), key="old_tok_s")
        fe.observe(LR, float(width), key="width")
        fe.observe(LR, float(width_old), key="width_old")
        if dec_rounds > 0 and free_cold > 0:
            fe.observe(LR, float(cold_per_round) / float(free_cold) - 1.0, key="extra_cold")
        if floor_slots is not None:   # §83 FORMHP-ROOM-FLOOR: the slots/layer floor in force and the extra cold share it predicted (against extra_cold, measured)
            fe.observe(LR, float(floor_slots), key="floor_slots")
        if floor_pred_extra is not None:
            fe.observe(LR, float(floor_pred_extra), key="floor_pred_extra")
    except Exception:  # noqa: BLE001
        pass


PF = "pendfree"
#: hypothesis (formhp-pendfree-1104): with the put payload released in stream order (not record_stream, which torch < 2.13 parks for the whole pass
#: while the pass pool routes) a prefill pass holds at most a few windows of payload beyond their producers: (allocator pending max + payload still
#: queued at a window entry) per row <= 0.02 MiB (230bq before: 0.376 MiB/row, 4075-4289 MiB at 10.7-11.6k rows). Physics DERIVED: ONE window's
#: payload in flight, (2 x hidden + 8 x top_k) B/row = 5200 B (0.005 MiB/row; formhp_pendfree.payload_b_per_row, measured per hold).
PF_TARGET = 0.02
PF_BEFORE_230BQ = 0.376


def _pf_physics(f, win_s) -> Tuple[Optional[float], str]:
    ph = f.samples.get("phys", [])
    return (fe.pct(ph, 0.5) if ph else None), "one_window_payload_in_flight:(2*hidden+8*top_k)B/row_measured_per_hold"


def _pf_verdict(f, win_s):
    n = int(f.seen.get("metric", 0))
    off = int(f.counters.get("off", 0))
    extra = (f"passes={n} off={off} pend_max_mib_row_p50={fe.fmt(fe.pct(f.samples.get('pend', []), 0.5))} "
             f"held_mib_row_p50={fe.fmt(fe.pct(f.samples.get('held', []), 0.5))} pend_last_mib_row_p50={fe.fmt(fe.pct(f.samples.get('last', []), 0.5))} "
             f"before_230bq={PF_BEFORE_230BQ} holds={int(f.counters.get('holds', 0))} finalized={int(f.counters.get('finalized', 0))} "
             f"fallback_capture={int(f.counters.get('fallback_capture', 0))}")
    if not n:
        return "NO_EFFECT", "no full-profile prefill pass in the window", extra
    if off and off == n:
        return "NO_EFFECT", "switched off (FLLIPER_FORMHP_PENDFREE=0): record_stream", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def pendfree_pass(rows: int, pend_max_mib: float, pend_last_mib: float, held_mib: float, phys_mib_row: Optional[float], on: bool,
                  stats: Dict[str, float]) -> None:
    """formhp_pendfree.note_pass_profile (formhp-pendfree-1104): one full-profile sampled prefill pass of FORMHP-PF-LAYERMEM."""
    try:
        fe.register(PF, "pending_plus_held_MiB_per_row_full_profile", PF_TARGET, None, cost="none(no_sync_no_buffer:one_event_per_put_stream_per_window)",
                    physics_src="unknown(no_hold_yet)", verdict_fn=_pf_verdict, physics_fn=_pf_physics)
        r = float(max(1, int(rows)))
        fe.observe(PF, (float(pend_max_mib) + float(held_mib)) / r)
        fe.observe(PF, float(pend_max_mib) / r, key="pend")
        fe.observe(PF, float(held_mib) / r, key="held")
        fe.observe(PF, float(pend_last_mib) / r, key="last")
        if phys_mib_row is not None:
            fe.observe(PF, float(phys_mib_row), key="phys")
        if not on:
            fe.count(PF, "off")
        for k in ("holds", "finalized", "fallback_capture"):
            f = _FE_LAST_PF.get(k, 0.0)
            cur = float(stats.get(k, 0.0) or 0.0)
            if cur > f:
                fe.count(PF, k, cur - f)
            _FE_LAST_PF[k] = cur
    except Exception:  # noqa: BLE001
        pass


_FE_LAST_PF: Dict[str, float] = {}


# ---- Strang D3 BF16-Dense-Kette (Paketplan v8 §4 D3) ---------------------------------------------------------------------------------------------------
BN16 = "bf16-narrow-bm"
#: hypothesis (formhp-bf16narrow-1104, D3-4a): at bs1 (8 rows) the BLOCK_M 16 tile of a raced BF16 GEMV takes <= 0.85 x the time of the BLOCK_M 64 tile
#: (a quarter of the tensor-core work; 230br in_proj-sized call: ~26 us of BM-64 MMA against a 47 us byte floor). Physics DERIVED per shape: the byte floor
#: over the wide tile's time (n x k x 2 B / 1792 GB/s) -- the narrow tile cannot beat the bytes. Measured once per shape by the eager self-test (cold graph
#: timing, the race's timer), so the line shows in the boot's first window.
BN16_TARGET = 0.85


def _bn16_physics(f, win_s) -> Tuple[Optional[float], str]:
    ph = f.samples.get("phys", [])
    return (fe.pct(ph, 0.5) if ph else None), "byte_floor_over_wide_us:n*k*2B/1792GB/s_per_shape"


def _bn16_verdict(f, win_s):
    ok = int(f.counters.get("on", 0))
    dec = int(f.counters.get("declined", 0))
    bits = int(f.counters.get("bits_differ", 0))
    extra = f"shapes_on={ok} shapes_declined={dec} bits_differ={bits} slower={int(f.counters.get('slower', 0))}"
    if not f.samples.get("metric"):
        return "NO_EFFECT", f"no shape served narrow ({dec} declined, {bits} for bits)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def bf16_narrow(n: int, k: int, ok: bool, narrow_us: Optional[float], wide_us: Optional[float], floor_us: float, why: str = "") -> None:
    """formhp_bf16_gemv._narrow_for (formhp-bf16narrow-1104): one shape's verdict -- the narrow tile's cold us over the wide tile's at rows 8."""
    try:
        fe.register(BN16, "narrow_us_over_wide_us_rows8_per_shape", BN16_TARGET, None, cost="one_eager_selftest_per_shape(3_rows_x_3_launches+2_timings)",
                    physics_src="unknown(no_shape_timed)", verdict_fn=_bn16_verdict, physics_fn=_bn16_physics)
        if narrow_us is not None and wide_us:
            fe.observe(BN16, float(narrow_us) / float(wide_us))
            fe.observe(BN16, float(floor_us) / float(wide_us), key="phys")
        fe.count(BN16, "on" if ok else "declined")
        if not ok and "differs" in str(why):
            fe.count(BN16, "bits_differ")
        if not ok and "not faster" in str(why):
            fe.count(BN16, "slower")
    except Exception:  # noqa: BLE001
        pass


BPDL = "bf16-pdl"
#: hypothesis (formhp-bf16pdl-1104, D3-2a): a chain of BF16 GEMVs launched with the programmatic attribute (wait first, weight tiles prefetched ahead of the
#: wait) replays in <= 0.92 x the plain chain's time (the dependent's launch and its first weight wave overlap the predecessor's tail: Basalt's 201 PDL
#: starts per window; S2-dense U1: 1.5..2.5 us launch + 1..2 us first weight wave per hop against ~10..30 us per BF16 GEMV). Physics DERIVED: the chain's
#: three byte floors over its plain time is the floor no launch mode can beat -- unknown here (the self-test chain's bytes are fixed: 2 x 2560 x 4096 +
#: 2560 x 2560 bf16 = 55 MB, 30.7 us at 1792 GB/s), reported as phys. Measured once by the BF16 chain self-test (8 rows, 50 graph replays per mode).
BPDL_TARGET = 0.92
BPDL_CHAIN_FLOOR_US = (2 * 2560 * 4096 + 2560 * 2560) * 2 / 1.792e6


def _bpdl_physics(f, win_s) -> Tuple[Optional[float], str]:
    ph = f.samples.get("phys", [])
    return (fe.pct(ph, 0.5) if ph else None), "chain_byte_floor_over_plain_us:55MB/1792GB/s"


def _bpdl_verdict(f, win_s):
    extra = (f"chain_ok={int(f.counters.get('ok', 0))} chain_failed={int(f.counters.get('failed', 0))} "
             f"plain_us={fe.fmt(fe.pct(f.samples.get('plain_us', [0.0]), 0.5))} pdl_us={fe.fmt(fe.pct(f.samples.get('pdl_us', [0.0]), 0.5))}")
    if f.counters.get("failed", 0):
        return "HARM", "the BF16 chain self-test failed: PDL off for the BF16 GEMV (named in FORMHP-PDL-SELFTEST BF16 FAILED)", extra
    if not f.samples.get("metric"):
        return "NO_EFFECT", "no timed chain (self-test passed without timing, or not run)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def bf16_pdl(ok: bool, plain_us: Optional[float], pdl_us: Optional[float], launches: int, why: str = "") -> None:
    """formhp_pdl.ensure_selftest_bf16 (formhp-bf16pdl-1104): the BF16 chain verdict and its captured replay times, plain vs with the attribute."""
    try:
        fe.register(BPDL, "pdl_chain_us_over_plain_chain_us_rows8", BPDL_TARGET, None, cost="the_bf16_chain_selftest_once_per_boot+one_graded_tile_per_shape",
                    physics_src="unknown(no_timed_chain)", verdict_fn=_bpdl_verdict, physics_fn=_bpdl_physics)
        fe.count(BPDL, "ok" if ok else "failed")
        if ok and plain_us and pdl_us is not None:
            fe.observe(BPDL, float(pdl_us) / float(plain_us))
            fe.observe(BPDL, BPDL_CHAIN_FLOOR_US / float(plain_us), key="phys")
            fe.observe(BPDL, float(plain_us), key="plain_us")
            fe.observe(BPDL, float(pdl_us), key="pdl_us")
    except Exception:  # noqa: BLE001
        pass

# ---- formhp-roomsmall-1104: small chunks priced from measured small passes ---------------------------------------------------------------------
RS = "room-small"
#: hypothesis (230bh ..._1104_055626: 99 of 191 room lends for chunks < 1024 rows, p50 320 rows lending p50 1513 MiB; 72597 demoted experts in 198
#: lends, the room RAM copy churn follows the demotions 1:1): a small pass priced at its MEASURED card growth instead of SMALL_SLACK x demand +
#: SMALL_FIXED_MIB + ring lends less for the same width. Metric: the price the measured hull gives a small width / the old price (lower is better;
#: target 0.6 = -40 % per small lend); physics = measured growth / old price (no price below what the pass took). HARM when a small pass took more
#: than its EFFECTIVE price min(old, hull) (review RS-5 -- under an under-booking; a hull above the old price keeps the old price and is judged
#: against THAT).
RS_TARGET = 0.6


def _rs_physics(f, win_s):
    v = f.samples.get("took_over_old", [])
    return (fe.pct(v, 0.9) if v else None), "measured_growth_over_old_price_p90"


#: R price measurement 1104: the effect of a smaller small-chunk lend shows in how OFTEN a
#: prefill pass has to grow the room (PFGAP grow_ms > 0: bisect without R 36 %, 230bh 68 %, 230bi 44 %) and in the room share of the pass's
#: scheduler time (room_ms / sched_ms: bisect ~21 %, 230bf/bh/bi 32-56 %), not in one lend's price. Soll: grow share <= 0.40 (bisect level)
#: over the passes run while the measured small price is in force; at least RS_GROW_MIN_PASSES of them before it judges.
RS_GROW_TARGET = 0.40
RS_GROW_MIN_PASSES = 30


def _rsf(v):
    return "-" if v is None else fe.fmt(v)


def _rs_share(f, tag):
    n = int(f.counters.get(f"pf_{tag}", 0))
    g = int(f.counters.get(f"pf_grow_{tag}", 0))
    share = f.samples.get(f"room_share_{tag}", [])
    return n, (g / n if n else None), (sum(share) / len(share) if share else None)


def _rs_verdict(f, win_s):
    n = int(f.counters.get("passes", 0))
    under = int(f.counters.get("under", 0))
    priced = int(f.counters.get("priced", 0))
    nb, gb, rb = _rs_share(f, "before")
    na, ga, ra = _rs_share(f, "priced")
    extra = (f"small_passes={n} priced_measured={priced} hull_below_old={priced}/{n} under_booked={under} took_mib_p50={fe.fmt(fe.pct(f.samples.get('took', []), 0.5))} "
             f"old_mib_p50={fe.fmt(fe.pct(f.samples.get('old', []), 0.5))} saved_mib_p50={fe.fmt(fe.pct(f.samples.get('saved', []), 0.5))} "
             f"grow_share_priced={_rsf(ga)} (n={na}, soll <= {RS_GROW_TARGET:.2f}, bisect 0.36, 230bh 0.68) grow_share_before={_rsf(gb)} "
             f"(n={nb}) room_share_priced={_rsf(ra)} room_share_before={_rsf(rb)} (room_ms / sched_ms per pass: bisect ~0.21, 230bf/bh/bi "
             f"0.32-0.56) (acceptance in the boot: CHUNK-ROOM give MiB per lend for chunks < 1024 rows, KVELASTIC demoted per minute, FORMHP-ROUND "
             f"cold_total)")
    if under:
        return "HARM", f"{under} small pass(es) took more than their effective price", extra
    if not priced:
        return "NO_EFFECT", f"{n} small passes measured, the measured price not in force yet", extra
    if na >= RS_GROW_MIN_PASSES and ga is not None:
        if ga <= RS_GROW_TARGET:
            return "OK", f"grow share {ga:.2f} <= {RS_GROW_TARGET:.2f} over {na} passes under the measured small price", extra
        return "NO_EFFECT", f"grow share {ga:.2f} > {RS_GROW_TARGET:.2f} over {na} passes under the measured small price", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def room_small_pass(rows: int, sched_ms: float, room_ms: float, grow_ms: float, priced: bool) -> None:
    """formhp_pfgap.emit (formhp-roomsmall-1104, R price measurement 1104): one prefill pass of any width -- did it grow the room, and the room
    share of its scheduler time; counted apart before / while the measured small price is in force (RS-5: in force = hull below the old price at
    the pass width)."""
    try:
        fe.register(RS, "measured_small_price_over_old", RS_TARGET, None, cost="-", lower_is_better=True,
                    physics_src="measured_growth_over_old_price", verdict_fn=_rs_verdict, physics_fn=_rs_physics)
        tag = "priced" if priced else "before"
        fe.count(RS, f"pf_{tag}")
        if float(grow_ms) > 0.0:
            fe.count(RS, f"pf_grow_{tag}")
        if float(sched_ms) > 0.0:
            fe.observe(RS, min(1.0, max(0.0, float(room_ms) / float(sched_ms))), key=f"room_share_{tag}")
    except Exception:  # noqa: BLE001
        pass


def room_small(rows: int, took: int, old: int, new) -> None:
    """formhp_chunk_fit._small_line (formhp-roomsmall-1104): one measured small pass -- its card growth, the old price, the EFFECTIVE measured price
    (None: the old price was in force). RS-5: the under-booking check compares the pass against min(old, hull) -- the price it ran under -- not
    against the bare hull."""
    try:
        fe.register(RS, "measured_small_price_over_old", RS_TARGET, None, cost="-", lower_is_better=True,
                    physics_src="measured_growth_over_old_price", verdict_fn=_rs_verdict, physics_fn=_rs_physics)
        fe.count(RS, "passes")
        mib = float(1 << 20)
        fe.observe(RS, float(took) / mib, key="took")
        fe.observe(RS, float(old) / mib, key="old")
        if old > 0:
            fe.observe(RS, float(took) / float(old), key="took_over_old")
        if new is not None:
            fe.count(RS, "priced")
            if old > 0:
                fe.observe(RS, float(new) / float(old))
            fe.observe(RS, max(0.0, float(old) - float(new)) / mib, key="saved")
        eff = float(new) if new is not None else float(old)
        if eff > 0 and int(took) > int(eff):
            fe.count(RS, "under")
    except Exception:  # noqa: BLE001
        pass


# ---- vram-haushalt ---------------------------------------------------------------------------------------------------------------------------
VH = "vram-haushalt"
#: hypothesis (formhp-vramhaus-1108; 230v7u: 11.7 GiB room held 76 s, up to 6.6 GiB free beside cold decode rounds):
#: one household per card returns the room at the pass end and lends only the measured need -- metric = free VRAM above the ledger's runtime line
#: that sat beside decode rounds running while the room was lent (MiB*s per minute; their victims compute on CPU / partner), target 0; component
#: held_after_end = room standing after a pass end (MiB*s per minute), target ~0 (it stands only until the next scheduler event).
VH_TARGET = 0.0
#: a standing room that more than this many MiB*s per minute was held while no stand was consumed by a pass = a hold the rule does not allow
VH_HELD_ALARM = 1024.0


def _vh_verdict(f, win_s):
    held = f.samples.get("held_after_end", [])
    extra = (f"free_cold_mib_s_per_min_p50={fe.fmt(fe.pct(f.samples.get('metric', []), 0.5))} "
             f"held_after_end_mib_s_per_min_p50={fe.fmt(fe.pct(held, 0.5))} stands={fe.fmt(fe.pct(f.samples.get('stands', []), 1.0))} "
             # EPISODE: the room standing across an open prefill episode -- its price, apart from the alarm above
             f"episode_held_mib_s_per_min_p50={fe.fmt(fe.pct(f.samples.get('episode_held', []), 0.5))} "
             f"episode_decode_beside={fe.fmt(fe.pct(f.samples.get('episode_decode_beside', []), 1.0))} "
             f"episode_relend_bound={fe.fmt(fe.pct(f.samples.get('episode_relend_bound', []), 1.0))} "
             f"gives={fe.fmt(fe.pct(f.samples.get('gives', []), 1.0))} decode_breaks={fe.fmt(fe.pct(f.samples.get('decode_breaks', []), 1.0))} "
             f"stale_answers={fe.fmt(fe.pct(f.samples.get('stale_answers', []), 1.0))} "
             # review A3 / (230v7v: lend/need p50 2.7x, 64-row passes 29-37 %): the room against the need and the prefill's damage
             f"lend_over_need_p50={fe.fmt(fe.pct(f.samples.get('lend_over_need_p50', []), 0.5))} "
             # review A14: the held prefill's wait -- held / early (no decide+grow) / rung / expired (expired >> rung = a ringer is missing) / foreign rings
             f"hold_held={fe.fmt(fe.pct(f.samples.get('wait_hold_held', []), 1.0))} hold_early={fe.fmt(fe.pct(f.samples.get('wait_hold_early', []), 1.0))} "
             f"hold_rung={fe.fmt(fe.pct(f.samples.get('wait_hold_rung', []), 1.0))} hold_expired={fe.fmt(fe.pct(f.samples.get('wait_hold_expired', []), 1.0))} "
             f"grant_uncapped={fe.fmt(fe.pct(f.samples.get('wait_grant_uncapped', []), 1.0))} ring_foreign={fe.fmt(fe.pct(f.samples.get('ring_foreign', []), 1.0))} "
             f"narrow_share={fe.fmt(fe.pct(f.samples.get('narrow_share', []), 0.5))} "
             # S2: physical waits instead of narrow passes, the relocations (where to, how long, what the prefill paid)
             f"wait_held={fe.fmt(fe.pct(f.samples.get('wait_held', []), 1.0))} wait_narrow={fe.fmt(fe.pct(f.samples.get('wait_narrow', []), 1.0))} "
             f"wait_granted={fe.fmt(fe.pct(f.samples.get('wait_granted', []), 1.0))} wait_ms_per_min={fe.fmt(fe.pct(f.samples.get('wait_ms_per_min', []), 0.5))} "
             f"relocations={fe.fmt(fe.pct(f.samples.get('relocations', []), 1.0))} reloc_to_v100={fe.fmt(fe.pct(f.samples.get('reloc_to_v100', []), 1.0))} "
             f"reloc_to_peer={fe.fmt(fe.pct(f.samples.get('reloc_to_peer', []), 1.0))} reloc_to_cpu={fe.fmt(fe.pct(f.samples.get('reloc_to_cpu', []), 1.0))} "
             f"reloc_job_ms_p50={fe.fmt(fe.pct(f.samples.get('reloc_job_ms_p50', []), 0.5))} "
             f"reloc_prefill_excess_ms={fe.fmt(fe.pct(f.samples.get('reloc_prefill_excess_ms', []), 1.0))} "
             # formhp-pfwidth-1109 F-B instrument: wall ms per move p50/p90 per target, the jobs' work vs wait, ticks per move, the ticks-per-move warnings
             + " ".join(f"reloc_move_ms_{q}_{k}={fe.fmt(fe.pct(f.samples.get(f'reloc_move_ms_{q}_{k}', []), 0.5))}"
                        for k in ("partner", "v100", "cpu") for q in ("p50", "p90")) + " "
             f"reloc_work_ms_p50={fe.fmt(fe.pct(f.samples.get('reloc_work_ms_p50', []), 0.5))} "
             f"reloc_wait_ms_p50={fe.fmt(fe.pct(f.samples.get('reloc_wait_ms_p50', []), 0.5))} "
             f"reloc_wait_share_p50={fe.fmt(fe.pct(f.samples.get('reloc_wait_share_p50', []), 0.5))} "
             f"reloc_ticks_per_move_p50={fe.fmt(fe.pct(f.samples.get('reloc_ticks_per_move_p50', []), 0.5))} "
             f"reloc_wait_warn={fe.fmt(fe.pct(f.samples.get('reloc_wait_warn', []), 1.0))}")
    hv = fe.pct(held, 0.5)
    if hv is not None and hv > VH_HELD_ALARM:
        return "IMPL_GAP", f"room held after the pass end {hv:.0f} MiB*s/min (the household lets it stand only until the next event)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _vals(f, key):
    """The window's samples of ``key``; the line's main metric (``f.hyp.metric``) lives under the key ``metric``."""
    return f.samples.get("metric" if key == f.hyp.metric else key, [])


def _fields(f, keys, how="max"):
    """formhp-bossfe-1109: ``key=value`` text of the window's samples (max = the worst reading of the window, p50 = the typical one)."""
    out = []
    for k in keys:
        vals = _vals(f, k)
        out.append(f"{k}={fe.fmt(max(vals) if how == 'max' else fe.pct(vals, 0.5)) if vals else 'na'}")
    return " ".join(out)


def _cmax(f, key, default=0.0):
    vals = _vals(f, key)
    return max(vals) if vals else default


#: formhp-bossfe-1109 (review A1): the fields each line prints (the evaluator prints only the main metric and ``extra``)
CW_FIELDS = ("wakes_per_min", "skipped_per_min", "saved_share", "progress_per_min", "timer_fires", "stalls", "fallback")
VB_FIELDS = ("cards", "cards_fresh", "cards_below_plan", "cards_below_hard", "room_mib", "stale_answers", "target_order", "target_reordered",
             "book_episode", "book_refused", "episode_end", "episode_end_cross", "episode_end_cards", "reloc_dest", "regions_lend", "regions_refused", "regions_return",
             "episode_decode_trim", "episode_decode_trim_repeat", "book_unlocked", "episode_eff_break", "eff_lent_ms", "eff_free_ms", "eff_lent_windows", "eff_free_windows", "eff_worse")
VK_FIELDS = ("free_mib", "asks", "grants", "refusals", "stale_answers", "fresh", "lend_ok", "v100", "swap_mib", "stage_mib", "armed_at_boot")


def _cw_verdict(f, win_s):
    """cascade-wake (every figure is the WINDOW's, ``formhp_cascade_wake.effect`` = the delta since the last fold, not a rate since the boot).
    HARM = a stall: the cascade had work, waited, no event pending, no deadline armed, nothing woke it for STALL_S (a lost event, the danger of the
    event path); IMPL_GAP = ``fallback`` (the old per-iteration poll stays); OK only when the event path demonstrably CARRIED cascade work in the
    window -- wakes > 0 AND progress > 0 AND skipped iterations > 0; anything else (an idle cascade: 0 wakes, 970 skipped) is MEASURED, never OK."""
    wk, sk, pr = _cmax(f, "wakes_per_min"), _cmax(f, "skipped_per_min"), _cmax(f, "progress_per_min")
    saved = sk / (sk + wk) if (sk + wk) > 0 else 0.0
    extra = _fields(f, [k for k in CW_FIELDS if k != "saved_share"]) + f" saved_share={saved:.2f} (window values)"
    if _cmax(f, "stalls") > 0:
        return "HARM", ("STALL: the cascade had work and waited with no event pending and no deadline armed (a lost event; "
                        f"{fe.fmt(_cmax(f, 'stalls'))} in the window)"), extra
    if _cmax(f, "fallback") > 0:
        return "IMPL_GAP", "the event path does not carry: the per-iteration tick stays (fallback)", extra
    if wk > 0 and pr > 0 and sk > 0:
        return "OK", (f"events woke the cascade {fe.fmt(wk)}/min and carried {fe.fmt(pr)} progress steps/min while {fe.fmt(sk)}/min iterations of the "
                      f"old tick were skipped (saved {saved:.0%}, window values)"), extra
    return "MEASURED", "the cascade had no carried work in the window (wakes / progress / skipped not all > 0): the saving is not rated", extra


RW_FIELDS = ("wakes_per_min", "pub_per_min", "pause_per_min", "end_per_min", "arrival_per_min", "bell_per_min", "door_per_min", "wakes_by_timeout",
             "idle_iters", "sock_masked", "errors", "ring_fail", "iters_per_round", "rounds")


def _rw_verdict(f, win_s):
    """runwake (formhp-runwake-1109; every figure is the WINDOW's). HARM = wakes through the safety timeout (an event nobody wrote: the finding the net
    exists for, target ~0) or poller errors; IMPL_GAP = iterations per consumed round above 2 (the event path does not carry; the 2 ms tick it replaced ran
    ~17); OK only with rounds > 0 AND iters_per_round <= 2 AND no timeout wake; no rounds in the window = MEASURED."""
    extra = _fields(f, RW_FIELDS)
    tmo, ipr, rounds = _cmax(f, "wakes_by_timeout"), _cmax(f, "iters_per_round"), _cmax(f, "rounds")
    if _cmax(f, "ring_fail") > 0:
        return "HARM", (f"{fe.fmt(_cmax(f, 'ring_fail'))} failed doorbell ring(s) (a TP peer's doorbell is not there: a key that does not match / a rank gone): a rank woken alone "
                        "meets the others only at their next event"), extra
    if tmo > 0 or _cmax(f, "errors") > 0:
        return "HARM", (f"{fe.fmt(tmo)} wake(s) through the safety timeout / {fe.fmt(_cmax(f, 'errors'))} poller error(s) in the window: an event nobody wrote "
                        "(target ~0)"), extra
    if rounds > 0 and ipr > 2.0:
        return "IMPL_GAP", f"{fe.fmt(ipr)} scheduler iterations per consumed round (target <= 2, the 2 ms tick it replaced ran ~17)", extra
    if rounds > 0:
        return "OK", f"{fe.fmt(ipr)} iterations per consumed round, no timeout wake: the RUN's scheduler thread is woken by events", extra
    return "MEASURED", "no consumed round in the window", extra


def runwake(eff: Dict[str, float]) -> None:
    """formhp-runwake-1109 (events, never a tick): the RUN scheduler thread's wakes per minute by source, wakes_by_timeout (the safety
    net's finding, target ~0) and the iterations per consumed round (target <= 2, 17 with the tick). Never raises."""
    try:
        name = "runwake"
        _reg_once(name, "iters_per_round", 2.0, 1.0, cost="one poller.poll per round on the scheduler thread (GIL released); the engine writes one eventfd per round",
                  verdict_fn=_rw_verdict, lower_is_better=True, physics_src="one iteration per consumed round (wake, consume, side hand-over, sleep)")
        fe.observe(name, float(eff.get("iters_per_round", 0.0)))
        for k in RW_FIELDS:
            if k != "iters_per_round":
                fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("runwake", exc)


def _vb_verdict(f, win_s):
    """vram-boss: HARM = a card below its hard floor (near OOM) or the measured EFF-GUARD says the effective round beside a lent room is worse than
    without one; otherwise the line only MEASURES (the Hauptverteiler's global figures have no target of their own)."""
    extra = _fields(f, VB_FIELDS)
    if _cmax(f, "cards_below_hard") > 0:
        return "HARM", f"{fe.fmt(_cmax(f, 'cards_below_hard'))} card(s) below the hard floor (near-OOM)", extra
    if _cmax(f, "eff_worse") > 0:
        return "HARM", ("EFF-GUARD: the effective round beside a lent room is worse than without one (lent "
                        f"{fe.fmt(_cmax(f, 'eff_lent_ms'))} ms vs free {fe.fmt(_cmax(f, 'eff_free_ms'))} ms)"), extra
    return "MEASURED", "global figures of the Hauptverteiler: no card below its hard floor, EFF-GUARD not worse or not measured", extra


def _vk_verdict(f, win_s):
    """vram-haushalt-kN: a partner card's mirror only MEASURES; NO_DATA while its source delivers nothing (V100: stale heartbeat; 3080: free never
    published)."""
    extra = _fields(f, VK_FIELDS)
    if _cmax(f, "v100") > 0 and _cmax(f, "fresh") <= 0:
        return "NO_DATA", "V100 heartbeat stale all window: the mirror carries no figures", extra
    if _cmax(f, "v100") <= 0 and _cmax(f, "free_mib") <= 0:
        return "NO_DATA", "the mirror's free was 0 all window (the peer board published nothing, or the card is really full)", extra
    return "MEASURED", "partner card mirror: figures only", extra


def _instrument_error(where: str, exc: BaseException) -> None:
    """formhp-bossfe-1109: an instrument exception of a line below is NAMED once per boot (``FORMHP-VRAMBOSS INSTRUMENT-ERROR where=... exc=...``): the
    lines swallowed a TypeError (``fe.register(target=None)``) and 230v7xa printed no ``vram-boss`` line for 40 min. Never raises."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        _vh.BOSS.instrument_error(f"feature_effect_lines.{where}", exc)
    except Exception as exc2:  # noqa: BLE001 -- the import itself failed: the logger, once per ``where`` (review E5)
        try:
            if where not in _IE_SAID:
                _IE_SAID[where] = True
                import logging as _logging

                _logging.getLogger(__name__).warning("FORMHP-VRAMBOSS INSTRUMENT-ERROR where=feature_effect_lines.%s exc=%s: %s (reporter: %s)", where,
                                                     type(exc).__name__, exc, type(exc2).__name__)
        except Exception:  # noqa: BLE001
            pass


_IE_SAID: Dict[str, bool] = {}


def _reg_once(name: str, *a, **kw) -> None:
    """formhp-bossfe-1109 (review E1): ``fe.register`` takes the fe lock blocking -- called once per line (a lock-free dict read decides), not at every fold."""
    if name not in fe._FEATURES:
        fe.register(name, *a, **kw)


def cascade_wake(eff: Dict[str, float]) -> None:
    """formhp-cascadewake-1109: the swap cascade's
    idle advance on events -- wakes per minute (the scheduler called the cascade) against the iterations the old per-iteration tick would have
    spent (skipped per minute), the progress chains, the one-shot deadlines, the fallback. Never raises."""
    try:
        name = "cascade-wake"
        _reg_once(name, "wakes_per_min", 0.0, 0.0, cost="one int read per scheduler iteration; the cascade only on an event",
                  verdict_fn=_cw_verdict, lower_is_better=True, physics_src="the old tick ran in every iteration while the cascade had work (skipped_per_min)")
        fe.observe(name, float(eff.get("wakes_per_min", 0.0)))
        for k in ("skipped_per_min", "progress_per_min", "timer_fires", "stalls", "fallback", "safe_steps", "edit_defer", "lane_open_defer", "chain_extra",
                  "chain_net"):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("cascade_wake", exc)


RELOC_EV = "reloc-event"


def reloc_event(eff: Dict[str, float]) -> None:
    """formhp-relocev-1109: the relocation job's wait decomposition folded per mode -- the cost line
    (fixed ms / ms per move) of the jobs in each mode (idle | decode | chain | run), moves per wake, state transitions per wake, the pick-up latency (event occurred ->
    the host took it) p50 / p90. Target: fixed < 50 ms, moves per wake > 1, pick-up idle < 2 ms. Never raises."""
    try:
        fe.register(RELOC_EV, "fit_fixed_ms_idle", 50.0, 0.0, cost="two clock reads and one tuple compare per cascade step with a job in flight; one dict lookup without",
                    lower_is_better=True, physics_src="the job's work is ~35 ms (stage + commit); everything above is waiting between an event and the cascade taking it")
        fe.observe(RELOC_EV, float(eff.get("fit_fixed_ms_idle", 0.0)))
        for k, v in eff.items():
            if k != "fit_fixed_ms_idle":
                fe.observe(RELOC_EV, float(v), key=k)
    except Exception:  # noqa: BLE001
        pass


def vram_haushalt_card(card: int, eff: Dict[str, float]) -> None:
    """formhp-vramhaus-1108: a partner card's household (3080 mirror, V100) -- its free VRAM, the
    asks it answered (PF2b stages), the grants / refusals, the V100 word's swap room / stage MiB and freshness. Never raises."""
    try:
        name = f"{VH}-k{int(card)}"
        _reg_once(name, "free_mib", 0.0, 0.0, cost="none: mirrored at the asking event from the peer's board, folded on the ledger's background thread",
                  verdict_fn=_vk_verdict, lower_is_better=False, physics_src="the card's free VRAM as its peer publishes it")
        fe.observe(name, float(eff.get("free_mib", 0.0)))
        for k in ("asks", "grants", "refusals", "stands", "gives", "stale_answers", "swap_mib", "stage_mib", "fresh", "armed_at_boot", "lend_ok", "v100"):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("vram_haushalt_card", exc)


def vram_boss(eff: Dict[str, float]) -> None:
    """formhp-vramboss-1109 (Hauptverteiler): the ONE VRAM decider's global figures -- free above the plan line summed over every
    card's fresh account (what no card uses), cards below the plan line / the hard floor, the room lent, and its global decisions (relocation target
    order by measured price, joint PF2b bookings, global returns). Folded on the ledger's background thread at most every 10 s. Never raises."""
    try:
        name = "vram-boss"
        _reg_once(name, "free_above_plan_mib", 0.0, 0.0, cost="none: decisions O(1) at events, the fold on the ledger's background thread",
                  verdict_fn=_vb_verdict, lower_is_better=True, physics_src="free VRAM above every card's plan line that no owner uses")
        fe.observe(name, float(eff.get("free_above_plan_mib", 0.0)))
        for k in ("cards", "cards_fresh", "cards_below_plan", "cards_below_hard", "room_mib", "stale_answers", "target_order", "target_reordered",
                  "book_episode", "book_refused", "episode_end", "episode_end_cross", "episode_end_cards", "reloc_dest", "regions_lend", "regions_refused", "regions_return",
                  "episode_eff_break", "eff_lent_ms", "eff_free_ms", "eff_lent_windows", "eff_free_windows", "eff_worse", "episode_decode_trim",
                  "episode_decode_trim_repeat", "book_unlocked",
                  # formhp-vramboss-s4-1109 S4a: the host room priced at the peer width (cuts, MiB the 5090 did not lend)
                  "plan_width", "plan_width_same", "width_host_capped", "width_lend_saved_mib",
                  # formhp-vramboss-s4d-1109 N1: the floor of the 5090 room's width inside an episode (lifts) and the room growths the episode still needed (after-effect, target ~0)
                  "width_floor_lifts", "width_regrow_in_episode",
                  # formhp-vramboss-s4d-1109 D1/D3: the peer room's record events and the way home of its CPU victims
                  "peer_room_lend_sent", "peer_room_return_nacks", "peer_back_jobs", "peer_back_moves",
                  # F4: CPU victims of a peer room, and of them those with a free partner card (target 0)
                  "peer_out_jobs", "peer_out_moves", "peer_cpu_victims", "peer_cpu_victims_with_free_partner", "peer_room_return_wait",
                  "target_order_hysteresis", "deadband_b11_refused",   # F3: near-ties the order kept instead of turning
                  "plan_width_gain_ms", "plan_width_price_ms", "peer_room_lends", "peer_room_nacks", "peer_room_mib",   # (pool_spills dropped: counted on the peer, FE peer-rows spills)
                  
                  "reloc_dest_pure", "reloc_dest_mixed",
                  # review-vramboss-s4-1109 B2/B3: a held room S4a did not shrink; passes S4a made narrower than the peer allowed (+ rows lost)
                  "width_held_kept", "width_s4a_narrower", "width_s4a_narrower_rows"):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
        # review s4d A5 / A6: the peer room's record latency (send -> ack at the plan boundary) and the cascade driver's own counters (``pr_<name>``: failed, stale, job_dropped,
        # lend_deferred, aborted, return_deferred, out_rounds, tail_plan_us ...)
        for k in ("lend_ack_ms", "return_ack_ms", "lend_defer_ms"):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
        for k in sorted(k for k in eff if str(k).startswith("pr_")):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("vram_boss", exc)


def pf2b_rest(eff: Dict[str, float]) -> None:
    """formhp-seats-1109 (PF2b-Überreste an den Decode): the bytes a PF2b episode / an unmapped seat pair returned and what they became -- MiB given to waiting seats, MiB given
    back as the room's expert rows, MiB left free over the plan line, the event's own ms, refusals named. Folded with ``vram-boss`` on the ledger's background thread."""
    try:
        name = "pf2b-rest"
        fe.register(name, "regranted_mib", None, 0.0, cost="none: one decision at the event, the fold on the ledger's background thread",
                    physics_src="the bytes an episode or a seat pair returns go to the decode in the same event")
        for k in ("returned_mib", "regranted_mib", "to_seats_mib", "left_mib", "regrant_ms_p90", "rest_withheld", "redistribute"):
            fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception:  # noqa: BLE001
        pass


def surplus_experts(eff: Dict[str, float]) -> None:
    """formhp-surplus-1109 F2: the measured VRAM over the plan line that became expert rows (``Hauptverteiler.surplus_event``). Main metric ``free_above_plan_mib`` (the
    worst fresh card; target <= ~200 MiB at rest); per card p50 / p90 (``free_above_plan_c<N>_p50 / _p90``), the MiB grown into rows, the MiB given up again to a pass /
    a seat, the ceiling (k_cap, virtual rows), the refusals. Folded with ``vram-boss`` on the ledger's background thread."""
    try:
        name = "surplus-experts"
        fe.register(name, "free_above_plan_mib", 200.0, 0.0, cost="none: one decision at each event, the fold on the ledger's background thread",
                    lower_is_better=True, physics_src="0: no free VRAM over the plan line needs to sit beside a decode while experts could hold it")
        if "free_above_plan_mib" in eff:
            fe.observe(name, float(eff["free_above_plan_mib"]))
        for k in sorted(eff):
            if k != "free_above_plan_mib":
                fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception:  # noqa: BLE001
        pass


def f5_bedarf(eff: Dict[str, float]) -> None:
    """formhp-f5bedarf-1110 (V158 / 7xc3c): the room sized by the NEED. Main metric ``target_over_need_p50`` (the granted room over the measured need; 7xc3c 2.11, target <= 1.35,
    only observed once a room was granted); the MiB lent, the MiB / slots / victim moves the NET sizing of a standing room saved against the old formula, the surplus handed back
    at the pass start, ``covered_lent`` = the standing room covered the need and yet more was lent (7xc3c 218, target 0), the stand trims at the pass end. Never raises."""
    try:
        name = "f5-bedarf"
        fe.register(name, "target_over_need_p50", 1.35, 0.0, cost="none: O(1) counters at the pass start / pass end, the fold on the ledger's background thread",
                    lower_is_better=True, physics_src="1.0: the room is the measured need (the slot rounding is the rest)")
        if "target_over_need_p50" in eff:
            fe.observe(name, float(eff["target_over_need_p50"]))
        for k in sorted(eff):
            if k != "target_over_need_p50":
                fe.observe(name, float(eff.get(k, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("f5_bedarf", exc)


def vram_haushalt(eff: Dict[str, float]) -> None:
    """formhp_vram_haus.effect_tick (the ledger's background evaluation, at most every 10 s): the household's figures per minute. Never raises."""
    try:
        fe.register(VH, "free_cold_mib_s_per_min", VH_TARGET, 0.0, cost="none: decisions O(1) at events, the fold on the ledger's background thread",
                    lower_is_better=True, physics_src="0: no free VRAM needs to sit beside a decode while the room is lent", verdict_fn=_vh_verdict)
        fe.observe(VH, float(eff.get("free_cold_mib_s_per_min", 0.0)))
        for k in ("wait_hold_held", "wait_hold_early", "wait_hold_rung", "wait_hold_expired", "wait_grant_uncapped", "ring_foreign",
                  "lend_over_need_p50", "narrow_share",
                  "held_after_end", "stands", "gives", "decode_breaks", "stale_answers", "wait_held", "wait_narrow", "wait_granted", "wait_ms_per_min",
                  "relocations", "reloc_to_v100", "reloc_to_peer", "reloc_to_cpu", "reloc_job_ms_p50", "reloc_prefill_excess_ms",
                  # formhp-pfwidth-1109 F-B instrument (the relocation's pace: ms per move per target, work vs wait, ticks per move)
                  "reloc_move_ms_p50_partner", "reloc_move_ms_p90_partner", "reloc_move_ms_p50_v100", "reloc_move_ms_p90_v100",
                  "reloc_move_ms_p50_cpu", "reloc_move_ms_p90_cpu", "reloc_work_ms_p50", "reloc_wait_ms_p50", "reloc_wait_share_p50",
                  "reloc_ticks_per_move_p50", "reloc_wait_warn",
                  "episode_held", "episode_ticks", "episode_decode_beside", "episode_relend_bound",
                  # formhp-haus3080-1109: the episode's decode-surplus breaks, the relocation cost line (LEIH-ETA), the PF2b regions' rebooked MiB
                  "episode_decode_surplus", "reloc_fit_fixed_ms", "reloc_fit_ms_per_move", "reloc_fit_jobs", "pf2b_rebook_mib",
                  # formhp-relocev-1109 S0: the lend before / after the pass with room demand, and the fit per relocation mode
                  "lend_before", "lend_after", "lend_none", "lend_before_share", "wait_hold_chained", "wait_hold_chained_early", "wait_hold_chained_narrow", "hold_ms_p50", "hold_ms_p90", "reloc_fit_fixed_ms_idle", "reloc_fit_fixed_ms_decode",
                  "reloc_fit_fixed_ms_chain", "reloc_fit_fixed_ms_run"):
            src = ("held_after_end_mib_s_per_min" if k == "held_after_end" else "episode_held_mib_s_per_min" if k == "episode_held" else k)
            fe.observe(VH, float(eff.get(src, 0.0)), key=k)
    except Exception as exc:  # noqa: BLE001
        _instrument_error("vram_haushalt", exc)
