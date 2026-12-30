"""LOOP-GUARD (stage 2 of the DEGEN-SUSPECT watch, managers/degen_detect.py): a request whose decode tail is an exact repetition
of a short pattern for thousands of tokens is finished, not left to run to ``max_new_tokens``.

Why: every NF boot of the day produced at least one request that
degenerated into the same token over and over -- `` hmm hmm hmm ...`` (token 84485, period 1) after a reasoning passage that had been
coherent up to a "doubt spiral" (``hmm hold on hmm hold: does ...``). 145213 rid f9791179 (out_len 64040, 10 min), 165056 rid 84b8d68f
(64036), 175900 rid 61fcd2a1, 193243 rid e9243a91 (234910-token prompt, 64001 tokens: 8684 verify rounds, 88.6 % of them with all 7
drafts correct -> DFlash "accept len: 8.00" at bs1 for 13 minutes, 135-142 tok/s, no other request served at full speed); the same
family on the 27B on 28.09 (rid pdflip-1-13) and on 26.-29.10. Stage 1 (the detokenizer's DEGEN-SUSPECT) named them; its ``on_stop``
hook was never wired to anything. This is the scheduler-side stage 2: ``Req.update_finish_state`` asks :func:`check` every
``CHECK_EVERY`` output tokens.

WHAT counts: the last ``WINDOW`` output ids of the request are periodic with a period <= ``max_period`` (default 16) over at least
``stop_span`` tokens (default 2048). An exact repetition of a <= 16-token pattern for 2048 tokens is not text any caller wants
(the detokenizer's own detection starts at span 512 and found 549-756 repetitions in every loop above; the loops then ran for another
60000 tokens). The decision depends only on the request's ``output_ids`` -> identical on every TP rank (rank-identical finish verdict).
WHAT happens: ``FINISH_REPETITION`` (OpenAI type "stop", matched "repetition_loop"): the request ends at the check, the seat is freed.
NOT done: no token is trimmed (the stream already carried them), no sampling parameter is touched.

Cost: one prefix-function pass over <= WINDOW ids every 256 output tokens of a request that has produced >= ``MIN_SPAN`` tokens
(~0.7 ms per 256 tokens, ~0.4 ms/s at bs1 140 tok/s, per request; no GPU, no sync).

Switches: FLLIPER_LOOP_GUARD (default 1), FLLIPER_LOOP_GUARD_STOP_SPAN (2048; the span that ends a request inside reasoning),
FLLIPER_LOOP_GUARD_STOP_SPAN_CONTENT (8192; after </think>, review 68), FLLIPER_LOOP_GUARD_MAX_PERIOD
(16), FLLIPER_LOOP_GUARD_STOP (default 1; 0 = detect + count only, the verification boot's way to see the unguarded loop).

FEATURE-EFFECT name=loop-guard: metric ``loop_tokens_past_stop_span`` = tokens of the repeating
tail past the applicable stop span when the guard acted (target <= 272 = one check interval + one accept step; a request left looping
runs ~62000 past it), sample ``span`` = the whole repeating tail, counters ``stopped_reasoning`` / ``stopped_content``, ``loop_s`` = wall seconds from
the first detection (span >= 512) to the end (target <= 60 s: no decode window with accept >= 7.9 for longer than a
minute), counters ``loops`` / ``stopped`` / ``unstopped`` (detected with STOP=0) and the cause fields ``period``, ``token`` (most repeated
id of the tail), ``ctx`` (prompt + output length at the end). verdict IMPL_GAP when any loop went unstopped or p90 loop_s > 60 s.
"""
from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

NAME = "loop-guard"
WINDOW = 2560            # last output ids examined inside reasoning (> STOP_SPAN default, so the span can reach it)
WINDOW_MARGIN = 512      # window = stop span + this margin (visible content: 8192 + 512)
CHECK_EVERY = 256
MIN_SPAN = 512           # span from which a tail counts as a loop (the first detection; same value as DEGEN_MIN_SPAN)
STOP_SPAN_DEFAULT = 2048
# review 68: legitimate visible output (zero arrays, matrices, base64 padding) can repeat a <= 16-token pattern for 2048 tokens; every
# loop of 02.11. sat inside the reasoning part (a doubt spiral). Visible content therefore needs 4x the span -- a loop runs to 64000,
# the extra 6144 tokens cost ~45 s once, a false stop of real content costs the caller its answer.
STOP_SPAN_CONTENT_DEFAULT = 8192
MAX_PERIOD_DEFAULT = 16
TARGET_LOOP_TOKENS = float(CHECK_EVERY + 16)   # tokens past the applicable stop span: one check interval + one accept step
TARGET_LOOP_S = 60.0


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def guard_on() -> bool:
    return _env("FLLIPER_LOOP_GUARD", "1").strip().lower() not in ("0", "false", "off", "no")


def stop_on() -> bool:
    return _env("FLLIPER_LOOP_GUARD_STOP", "1").strip().lower() not in ("0", "false", "off", "no")


def stop_span() -> int:
    try:
        return max(MIN_SPAN, int(float(_env("FLLIPER_LOOP_GUARD_STOP_SPAN", str(STOP_SPAN_DEFAULT)))))
    except (TypeError, ValueError):
        return STOP_SPAN_DEFAULT


def stop_span_content() -> int:
    try:
        return max(MIN_SPAN, int(float(_env("FLLIPER_LOOP_GUARD_STOP_SPAN_CONTENT", str(STOP_SPAN_CONTENT_DEFAULT)))))
    except (TypeError, ValueError):
        return STOP_SPAN_CONTENT_DEFAULT


def in_content(req: Any) -> bool:
    """True once the reasoning part ended (``Req._is_reasoning_over``, kept by the scheduler from think_end_id when --reasoning-parser
    is set; without a parser it stays False and every token counts as reasoning)."""
    return bool(getattr(req, "_is_reasoning_over", False))


def span_for(req: Any) -> int:
    return stop_span_content() if in_content(req) else stop_span()


def max_period() -> int:
    try:
        return max(1, int(float(_env("FLLIPER_LOOP_GUARD_MAX_PERIOD", str(MAX_PERIOD_DEFAULT)))))
    except (TypeError, ValueError):
        return MAX_PERIOD_DEFAULT


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "loop_tokens_past_stop_span", TARGET_LOOP_TOKENS, None,
                        cost="request_ends_at_the_loop(stop,matched=repetition_loop)", lower_is_better=True,
                        physics_src="none derived: a policy bound (stop span + one check interval), not a machine limit",
                        verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    toks = f.samples.get("metric", [])
    secs = f.samples.get("loop_s", [])
    ctx = f.samples.get("ctx", [])
    c = f.counters
    loops, stopped, unstopped = int(c.get("loops", 0)), int(c.get("stopped", 0)), int(c.get("unstopped", 0))
    extra = (f"loops={loops} stopped={stopped} unstopped={unstopped} stopped_reasoning={int(c.get('stopped_reasoning', 0))} "
             f"stopped_content={int(c.get('stopped_content', 0))} stop_span={stop_span()} stop_span_content={stop_span_content()} "
             f"span_p90={fe.pct(f.samples.get('span', []), 0.9):.0f} max_period={max_period()} "
             f"loop_s_p90={fe.pct(secs, 0.9):.1f} loop_s_max={max(secs) if secs else 0.0:.1f} ctx_p50={fe.pct(ctx, 0.5):.0f} "
             f"period_max={int(max(f.samples.get('period', [0])))} token={_top_token(f)}")
    if unstopped:
        return "IMPL_GAP", f"{unstopped} loop(s) detected and not stopped (FLLIPER_LOOP_GUARD_STOP=0 or a stop that did not act)", extra
    p90s = fe.pct(secs, 0.9)
    if secs and p90s > TARGET_LOOP_S:
        return "IMPL_GAP", f"loop wall p90 {p90s:.1f} s > {TARGET_LOOP_S:.0f}", extra
    if toks and fe.pct(toks, 0.9) > TARGET_LOOP_TOKENS:
        return "IMPL_GAP", f"loop tokens p90 {fe.pct(toks, 0.9):.0f} > {TARGET_LOOP_TOKENS:.0f}", extra
    if not loops:
        return "OK", "no repetition loop in the window", extra
    return "OK", f"{stopped} loop(s) ended at <= {TARGET_LOOP_TOKENS:.0f} tokens and <= {TARGET_LOOP_S:.0f} s", extra


_TOKENS: Counter = Counter()


def _top_token(f: Any) -> str:
    return "-" if not _TOKENS else "+".join(f"{t}x{n}" for t, n in _TOKENS.most_common(3))


def check(req: Any, now: Optional[float] = None) -> Optional[Tuple[int, int]]:
    """Examine ``req.output_ids``. Returns ``(period, span)`` when the guard decided to FINISH the request (the caller sets the reason),
    else None. Counts and feeds the effect line; never raises into the scheduler."""
    try:
        if not guard_on():
            return None
        ids = req.output_ids
        n = len(ids)
        d = req.__dict__
        if n < d.get("_lg_next", MIN_SPAN):
            return None
        d["_lg_next"] = n + CHECK_EVERY
        from flliper.srt.managers.degen_detect import tail_period

        kind = "content" if in_content(req) else "reasoning"
        need = span_for(req)
        window = ids[-max(WINDOW, need + WINDOW_MARGIN):]
        found = tail_period(window, max_period(), 8, MIN_SPAN)
        if found is None:
            return None
        period, span = found
        t = time.monotonic() if now is None else now
        first = d.setdefault("_lg_first_t", t)
        fe = _fe()
        if fe is not None and not d.get("_lg_counted"):
            d["_lg_counted"] = True
            fe.count(NAME, "loops")
            logger.warning("LOOP-GUARD rid=%s tail repeats a %d-token pattern over %d tokens (out_len=%d ctx=%d token=%s kind=%s stop_span=%d stop=%s)",
                           getattr(req, "rid", "?"), period, span, n, n + len(getattr(req, "origin_input_ids", ()) or ()), window[-1],
                           kind, need, "on" if stop_on() else "off")
        if span < need:
            return None
        if not stop_on():
            if fe is not None and not d.get("_lg_unstopped"):
                d["_lg_unstopped"] = True
                fe.count(NAME, "unstopped")
            return None
        if fe is not None:
            fe.observe(NAME, float(span - need))   # metric = tokens past the applicable stop span (kind-independent target)
            fe.observe(NAME, float(span), "span")
            fe.count(NAME, "stopped_" + kind)
            fe.observe(NAME, max(0.0, t - first), "loop_s")
            fe.observe(NAME, float(period), "period")
            fe.observe(NAME, float(n + len(getattr(req, "origin_input_ids", ()) or ())), "ctx")
            fe.count(NAME, "stopped")
            _TOKENS[int(window[-1])] += 1
        logger.warning("LOOP-GUARD STOP rid=%s kind=%s period=%d span=%d out_len=%d loop_s=%.1f -- the request is finished (type stop, matched repetition_loop)",
                       getattr(req, "rid", "?"), kind, period, span, n, max(0.0, t - first))
        return period, span
    except Exception as e:  # noqa: BLE001 -- a guard that fails leaves the request as it was
        if not getattr(check, "_said", False):
            check._said = True  # type: ignore[attr-defined]
            logger.warning("LOOP-GUARD failed: %s: %s (named once; the request continues)", type(e).__name__, e)
        return None
