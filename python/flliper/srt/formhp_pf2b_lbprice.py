# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-lbprice-1124 (134): what a LAYER-BOUND PF2b episode costs and wins, from this boot's MEASURED episodes -- and from that the
prompt length from which it pays (plan 0a, work step 6: "Tempo
gegen normal bei mehreren Promptlaengen, Schwelle + Schnitt").

Why: the planner (formhp_pf2b_stages) prices the multi-sender form of 08.-13.11. -- Z1C42 (c051bb8097): "planned_tok_s=11129
planner_pf2a_tok_s=7696 gain_planned=+44.6%" beside a measured "tok_s=4337" -- and knows nothing of what a layer-bound episode costs AROUND its
passes: the placement and the stage cards' build before the first block ("PREP phases ms: ... arm 1177 | armwait 617 | go 61 | ready 92", no
forward runs meanwhile) and the put-back behind the last ("SWITCH back ... back_ms=1584"). Measured on 24.11.: today's path 72 064 tokens in
20.1-21.3 s and 142 458 in 41.4 s (P2B124); the layer-bound episode 23.9-25.6 s at 72k -- its passes are faster (3877-4337 tok/s an episode
against ~3400 of the whole request), the fixed part eats it. Every episode ran FORCED (FLLIPER_FORMHP_PF2B_FORCE_FIRST_N); a verdict of its
own the form does not have.

What this module does (no model beyond one line, no clock, no thread): it keeps, per episode that ran its passes to the end, (tokens, the
synced wall of its stage passes, the blocking preparation, the end) and answers with their MEDIANS:

    stage(rest)  = fix + rest / v_stage          fix = preparation + end,  v_stage = tokens / stage wall
    today(rest)  = rest / v_today                v_today = today's measured rounds near the scheduler's chunk (formhp_pf2b_gain)
    break-even   = fix / (1 / v_today - 1 / v_stage)      (none while v_stage <= v_today)

v_stage is the rate of the episodes as they ran (their passes' ramp in and out included): for a longer rest it is on the low side -- the
break-even it names is an UPPER bound of the true one, never an invitation. An INSTRUMENT until its line has been read beside measured
requests of several lengths: one ``FORMHP-PF2B-LBPRICE`` line per episode; the gate does not read it yet.

Switch ``FLLIPER_FORMHP_PF2B_LBPRICE`` (default ON; 0 = no line, nothing kept)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-LBPRICE"
ENV = "FLLIPER_FORMHP_PF2B_LBPRICE"
#: episodes kept (the newest)
KEEP = 16
#: an episode below this many tokens says little about the rate (one piece of the pipeline is 16 384 rows)
MIN_TOKENS = 16384

_LOCK = threading.Lock()
_EPS: List[Tuple[int, float, float, float]] = []      # (tokens, stage wall ms, preparation ms, end ms)


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    with _LOCK:
        del _EPS[:]


def _median(v: List[float]) -> float:
    s = sorted(v)
    n = len(s)
    return 0.0 if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def measured() -> Optional[Tuple[float, float, int]]:
    """(v_stage tok/s, fix ms, episodes) -- the medians of this boot's kept episodes; None before the first."""
    with _LOCK:
        eps = list(_EPS)
    if not eps:
        return None
    return _median([t / w * 1e3 for t, w, _p, _e in eps]), _median([p + e for _t, _w, p, e in eps]), len(eps)


def carried(rows: int, v_carry: float) -> Optional[float]:
    """formhp-pf2b-lbgatelock-1126 (282): the stage wall (ms) of ``rows`` rows by this boot's kept episodes, each carried to that length at
    ``v_carry`` tok/s -- ``wall_i + (rows - tokens_i) / v_carry`` -- the median of them (never below the rows at ``v_carry`` alone). None =
    nothing kept / no rate."""
    with _LOCK:
        eps = [(float(t), float(w)) for t, w, _p, _e in _EPS]
    if not eps or float(v_carry) <= 0.0:
        return None
    return max(float(rows) / float(v_carry) * 1e3, _median([w + (float(rows) - t) / float(v_carry) * 1e3 for t, w in eps]))


def breakeven(v_stage: float, fix_ms: float, v_today: float) -> Optional[float]:
    """The rest (tokens) from which the episode is as fast as today's path; None = never (its passes are not faster than today's)."""
    if v_stage <= 0.0 or v_today <= 0.0 or v_stage <= v_today:
        return None
    return float(fix_ms) / 1e3 / (1.0 / float(v_today) - 1.0 / float(v_stage))


def price(rest_tokens: int, v_today: float) -> Optional[Dict[str, Any]]:
    """What an episode over ``rest_tokens`` would cost by this boot's medians against today's ``v_today`` tok/s; None = nothing measured yet."""
    m = measured()
    if m is None or v_today <= 0.0 or int(rest_tokens) <= 0:
        return None
    v_stage, fix, n = m
    stage_ms = fix + float(rest_tokens) / v_stage * 1e3
    today_ms = float(rest_tokens) / float(v_today) * 1e3
    return {"stage_ms": stage_ms, "today_ms": today_ms, "gain": today_ms / stage_ms - 1.0, "v_stage": v_stage, "fix_ms": fix, "n": n,
            "breakeven": breakeven(v_stage, fix, float(v_today))}


#: the gain the planner asks of a stage plan (formhp_pf2b_stages.MIN_GAIN): the shadow verdict reads the same line
MIN_GAIN = 0.10

#: formhp-pf2b-lbgate-1125 (187): the natural verdict of a layer-bound plan reads this boot's measured price (default on; 0 = the planner's)
GATE_ENV = "FLLIPER_FORMHP_PF2B_LBPRICE_GATE"
#: ... once this many episodes are measured (before: the planner's verdict stands -- the first episodes are how a measure comes to be)
GATE_MIN_EPISODES = 3
#: the first pass of a request runs today's way before the episode is READY: these rows are not the episode's
GATE_FIRST_PASS_ROWS = 16384
#: a fit of wall = ramp + tokens / v needs the kept episodes to differ by this factor in length
FIT_MIN_SPREAD = 1.5
#: formhp-pf2b-lbfit-1126 (262): two episodes closer in length than this share of the shorter one say nothing about the slope
FIT_PAIR_MIN_FRAC = 0.25
#: formhp-pf2b-lbgatelock-1126 (282): the boot's own line needs this many episode pairs that differ in length -- and no ONE episode in all of them
FIT_MIN_PAIRS = 3


#: formhp-pf2b-lbseed-1125 (188): the line a boot starts with, until it has GATE_MIN_EPISODES of its own -- MEASURED, three cards (5090 +
#: two RTX 3080), Z1C86 boot a (b6301997a1) 25.11., 13 episodes: steady rate, fill + drain, preparation + end, and today's
#: rate in a 16 384-row pass ("4791 tok/s, near-all"). As formhp_pf2b_stages.SEED: figures of THIS rig, replaced by the boot's own measure.
#: formhp-pf2b-lbseedtoday-1127 (297): ``v_today`` was 4800 ("4791 tok/s, near-all", a 16 384-row pass of Z1C86 at a short prefix). It is
#: the rate the boot's FIRST long request is judged by (today's rate is unmeasured until a request has run a full pass today's way), and
#: it read too high: Z1D72 (c6bd8dd939) and Z1D74 (aca86207e8), the first unforced 124 801-token request of each boot:
#: "verdict=pf2a reason=layer-bound ... 108417 episode rows -> stage 22258 ms (SEED ...) vs today 22587 ms (4800 tok/s) = +1.5 % (needs
#: +10 %)", "episode=3 refused: planner verdict pf2a (today's path)" -- the request took 35.1 / 35.0 s; the SAME request 38 s later:
#: "vs today 27007 ms (4014 tok/s) = +21.3 %" / "vs today 26833 ms (4040 tok/s) = +20.6 %", verdict=stages, 27.5 / 27.4 s. Today's rate
#: as those boots measured it over a long request's passes: 4014 and 4040 tok/s (Z1D5x: 3945, 4100). The stage line's three figures stay
#: (three cards; five cards run ahead of it: "fix 3127 + fill/drain 4826 ms + rows at 9162 tok/s (line through 7 episode(s))").
SEED: Dict[str, float] = {"v_inf": 7000.0, "ramp_ms": 3700.0, "fix_ms": 3070.0, "v_today": 4030.0}
#: what ``v_today`` was before (297)
SEED_V_TODAY_BEFORE = 4800.0
SEED_ENV = "FLLIPER_FORMHP_PF2B_LBPRICE_SEED"


def seed_on() -> bool:
    return str(os.environ.get(SEED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def gate_on() -> bool:
    return str(os.environ.get(GATE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def fit() -> Optional[Tuple[float, float, int]]:
    """formhp-pf2b-lbgate-1125 (187): (v_inf tok/s, ramp ms, episodes) -- the line ``stage wall = ramp + tokens / v_inf`` through the kept
    episodes; None while they do not differ enough in length (FIT_MIN_SPREAD) or the line does not rise.

    formhp-pf2b-lbfit-1126 (262): the line is the MEDIAN one (Theil-Sen: the median slope of the episode pairs that differ in length, the median
    of the walls left over), not least squares. Z1D57 (dfac25ee9e), the boot's first five episodes: 63 872 tokens in 28 639 ms (the
    boot's FIRST episode: the V100 stages load their weights, 2230 tok/s), then 63 744 in 12 347, 120 640 in 20 845, 198 272 in 33 451 and 202 368
    in 34 261 ms. Least squares through all five: "fix 5075 + fill/drain 12862 ms + rows at 9947 tok/s (line through 5 episode(s))" -- a line no
    episode lies on (the four warm ones: ~6400 tok/s and ~2.4 s); with it the 125k request read "-4.8 % (needs +10 %)" and went today's way for
    the rest of the boot's window. One slow episode (the first of a boot, or the one in nine of #46) must not bend the line.

    The median rate of :func:`measured` carries the pipeline's fill and drain in every episode and so reads low for a long rest (the
    docstring above says so). Z1C86 boot a (b6301997a1), 13 episodes: 49 152 tokens in 10.2-11.3 s (4367-4804 tok/s), 98 304
    in 17.1-18.4 s (5332-5763) -- one line through them: ~7000 tok/s once the pipeline is full, ~3.7 s of fill and drain an episode. With
    the 3.07 s around the passes (preparation + end) that is ~6.8 s fixed against today's 4800 tok/s in a pass: break-even ~103 000
    tokens -- 72k slower, 125k level, 206k faster, as measured."""
    with _LOCK:
        eps = [(float(t), float(w)) for t, w, _p, _e in _EPS]
    n = len(eps)
    if n < 3:
        return None
    xs = [t for t, _w in eps]
    if min(xs) <= 0.0 or max(xs) < FIT_MIN_SPREAD * min(xs):
        return None
    pairs = [(i, j) for i, (t1, _w1) in enumerate(eps) for j, (t2, _w2) in enumerate(eps) if j > i
             and abs(t2 - t1) >= FIT_PAIR_MIN_FRAC * min(t1, t2)]          # every pair that differs in length
    if len(pairs) < FIT_MIN_PAIRS or any(all(i in pr for pr in pairs) for i in range(n)):
        # formhp-pf2b-lbgatelock-1126 (282): an episode that stands in EVERY pair IS the slope. Z1D68 (8f144153df), the boot's
        # first seven episodes: six of 63 808-69 376 rows (13.5-14.2 s warm) and ONE of 122 112 rows that ran 26 960 ms (the 5090 landed
        # 295 ms a block instead of 170: a slow episode, #46) -- "fix 3058 + fill/drain 0 ms + rows at 4391 tok/s (line through 7
        # episode(s))", and every long request of the boot read "-6.0 % (needs +10 %)" / "-1.8 %": 125k and 206k went today's way (33 s,
        # 55-57 s) where the forced episodes of the boot before ran 26.6 s and 41.2 s. A verdict "today" measures no further long episode:
        # the line could not mend itself. Until the slope rests on more than one episode the verdict carries the episodes it has
        # (:func:`carried`, plan_verdict).
        return None
    slopes = [(eps[j][1] - eps[i][1]) / (eps[j][0] - eps[i][0]) for i, j in pairs]          # ms a token
    if not slopes:
        return None
    slope = _median(slopes)
    if slope <= 0.0:
        return None
    return 1e3 / slope, max(0.0, _median([w - slope * t for t, w in eps])), n


def plan_verdict(rest_tokens: int, v_today: float) -> Optional[Dict[str, Any]]:
    """formhp-pf2b-lbgate-1125 (187): what this boot's measured layer-bound episodes say about a request of ``rest_tokens`` against today's
    ``v_today`` tok/s -- {"verdict": "stages" | "today", "gain", "stage_ms", "today_ms", "text"}; None = nothing to say (the switch off,
    fewer than GATE_MIN_EPISODES kept, today's rate unmeasured): the planner's verdict stands.

    stage = fix (median preparation + end) + ramp + episode rows / v_inf by :func:`fit`, else fix + rows / median rate; the request's first
    pass (GATE_FIRST_PASS_ROWS) runs today's way either way and is on neither side. "stages" needs MIN_GAIN, as the planner's line."""
    if not enabled() or not gate_on():
        return None
    rows = max(0, int(rest_tokens) - GATE_FIRST_PASS_ROWS)
    if rows <= 0:
        return None
    m = measured()
    own = m is not None and int(m[2]) >= GATE_MIN_EPISODES
    if not own and not seed_on():
        return None                                  # nothing measured, no seed: the planner's verdict stands
    if float(v_today) <= 0.0:
        # (188) today's rate unmeasured (the boot's first long request is planned before its first pass ran): the seed's
        if not seed_on():
            return None
        v_today = float(SEED["v_today"])
    if own:
        v_med, fix, n = m
        f = fit()
        if f is not None:
            stage_ms, how = fix + f[1] + rows / f[0] * 1e3, f"fix {fix:.0f} + fill/drain {f[1]:.0f} ms + rows at {f[0]:.0f} tok/s (line through {f[2]} episode(s))"
        else:
            # (282) no line of its own yet: every kept episode is CARRIED to this length -- its wall plus the rows it lacks (or less the rows it
            # has too many) at the steady rate of the seed's line (its own median rate with the seed off) -- and the median of those decides.
            # At the episodes' own length that is their median wall; for a longer rest it no longer charges the pipeline's fill and drain
            # once per 64k rows (the median RATE of short episodes did: "rows at the median 4600 tok/s" read -2 % for a 125k request).
            v_carry = float(SEED["v_inf"]) if seed_on() else float(v_med)
            wall = carried(rows, v_carry)
            stage_ms = fix + (wall if wall is not None else rows / v_med * 1e3)
            how = (f"fix {fix:.0f} ms + the median of {n} episode(s) carried to this length at {v_carry:.0f} tok/s "
                   f"({'the rate of the rig\'s measured line' if seed_on() else 'their median rate'}; a line of its own needs episodes of two lengths, more than one at each end)")
    else:
        # (188) fewer than GATE_MIN_EPISODES of this boot: the seed line (the first long requests of a boot are judged like the later ones)
        stage_ms = float(SEED["fix_ms"]) + float(SEED["ramp_ms"]) + rows / float(SEED["v_inf"]) * 1e3
        how = (f"SEED: fix {SEED['fix_ms']:.0f} + fill/drain {SEED['ramp_ms']:.0f} ms + rows at {SEED['v_inf']:.0f} tok/s "
               f"({0 if m is None else int(m[2])} of {GATE_MIN_EPISODES} episodes measured this boot)")
    today_ms = rows / float(v_today) * 1e3
    gain = today_ms / stage_ms - 1.0
    verdict = "stages" if gain >= MIN_GAIN else "today"
    return {"verdict": verdict, "gain": gain, "stage_ms": stage_ms, "today_ms": today_ms,
            "text": (f"layer-bound, measured this boot: {rows} episode rows -> stage {stage_ms:.0f} ms ({how}) vs today {today_ms:.0f} ms "
                     f"({float(v_today):.0f} tok/s) = {100.0 * gain:+.1f} % (needs {100.0 * MIN_GAIN:+.0f} %)")}


def plan_shadow(rest_tokens: int, *, forced: Any = None) -> str:
    """(134b) at an episode's PLAN: what this boot's measured episodes say about a rest of ``rest_tokens`` -- one line, the verdict the gate
    WOULD give by it (it does not: every layer-bound episode runs forced until this line has been read beside measured requests). Today's
    rate = formhp_pf2b_gain's rounds near the scheduler's chunk. "" with the switch off or nothing measured yet. Never raises."""
    if not enabled():
        return ""
    try:
        from flliper.srt import formhp_pf2b_gain as _g

        ms, src = _g.predict_today_ms(16384)
        v_today = (16384.0 / ms * 1e3) if ms else 0.0
        p = price(int(rest_tokens), v_today)
        if p is None:
            return ""
        be = p["breakeven"]
        verdict = "stages" if p["gain"] >= MIN_GAIN else "today"
        line = (f"{MARK} plan: rest={int(rest_tokens)} tokens -> by this boot's {p['n']} measured episode(s) (v_stage={p['v_stage']:.0f} tok/s, "
                f"fix={p['fix_ms']:.0f} ms) stage {p['stage_ms']:.0f} ms vs today {p['today_ms']:.0f} ms ({v_today:.0f} tok/s, {src}) = "
                f"{100.0 * p['gain']:+.1f} % -> SHADOW verdict={verdict} (needs {100.0 * MIN_GAIN:+.0f} %; break-even rest "
                + ("NEVER" if be is None else f"{be:.0f} tokens") + f"; forced={forced if forced is not None else '-'}; the gate does not read "
                "this yet; formhp-pf2b-lbprice-1124)")
        logger.info("%s", line)
        return line
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def note_episode(*, episode: Any, tokens: int, wall_ms: float, prep_ms: float, end_ms: float, v_today: float, today_src: str = "-",
                 counted: bool = True) -> str:
    """One episode that ran: kept (``counted``: its passes ran to their end; >= MIN_TOKENS) and said. -> the line ("" with the switch off). Never raises."""
    if not enabled():
        return ""
    try:
        tokens, wall_ms, prep_ms, end_ms = int(tokens), float(wall_ms), max(0.0, float(prep_ms)), max(0.0, float(end_ms))
        if tokens <= 0 or wall_ms <= 0.0:
            return ""
        keep = bool(counted) and tokens >= MIN_TOKENS
        if keep:
            with _LOCK:
                _EPS.append((tokens, wall_ms, prep_ms, end_ms))
                del _EPS[:-KEEP]
        v_ep, fix_ep = tokens / wall_ms * 1e3, prep_ms + end_ms
        own_stage = fix_ep + wall_ms
        if v_today > 0.0:
            own_today = tokens / float(v_today) * 1e3
            own = f"stage {own_stage:.0f} ms vs today {own_today:.0f} ms = {100.0 * (own_today / own_stage - 1.0):+.1f} %"
        else:
            own = f"stage {own_stage:.0f} ms, today unmeasured"
        m = measured()
        if m is None:
            boot = "boot: nothing kept yet"
        else:
            be = breakeven(m[0], m[1], float(v_today)) if v_today > 0.0 else None
            boot = (f"boot medians over {m[2]} episode(s): v_stage={m[0]:.0f} tok/s fix={m[1]:.0f} ms -> break-even rest "
                    + ("unknown (today unmeasured)" if v_today <= 0.0 else
                       "NEVER (the stage passes are not faster than today's)" if be is None else f"{be:.0f} tokens"))
        line = (f"{MARK} episode={episode} tokens={tokens} stage_wall_ms={wall_ms:.0f} ({v_ep:.0f} tok/s) fix_ms={fix_ep:.0f} (preparation {prep_ms:.0f} "
                f"+ end {end_ms:.0f}) today_tok_s={float(v_today):.0f} ({today_src}) -> this episode: {own}{'' if keep else ' [not kept]'} | {boot} "
                f"(stage(rest) = fix + rest / v_stage against rest / today; an instrument: the gate does not read it; {ENV}=0 = off; "
                "formhp-pf2b-lbprice-1124)")
        logger.info("%s", line)
        return line
    except Exception:  # noqa: BLE001 -- an instrument
        return ""
