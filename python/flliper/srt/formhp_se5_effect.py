# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108 (review A5): FEATURE-EFFECT se5-devcollect -- does the device-ordered collect take the collect off the host thread?

formhp-pfwidth-1109 F-C (prefill-7xa-ursache-1109.md: "FEATURE-EFFECT se5-devcollect urteilt in 7xa nie, passes=0"): ``MIN_TOKENS`` 4096 -> 2048 (90 of the
96 passes of 230v7xa lie at 2048-3071 tokens), and the line carries the CARD time of the pass beside the host ms: ``moe_card`` and ``dense_card``
ms per 1k tokens (PREFILLCLOCK ``_split``: CUDA events over the MoE windows / the gaps between them) and the wait inside the window
``moe_card - host_tier - cold_convert - cold_compute`` -- the host ms alone say nothing about the wall of a card- and peer-bound pass. Per size class
2048-3071 / 3072-4095 / 4096+ (the cells the acceptance of the next boot reads: class 2048-3071 moe/dense ms per ktok).

Metric per host prefill pass >= ``MIN_TOKENS``: the host's collect ms per 1k tokens (PREFILLCLOCK collect_ms = the queueing of the device collect +
the ready-order chunks that fell back) PLUS the round end's block (end_wait), against the prior of the ready-order host collect of 230v7t (61 ms
per 1k). Also booked: end_wait ms, prefill tok/s per pass, the share of chunks that fell back to the host
collect (a pass whose every chunk fell back is no DEVCOLLECT pass -- booked as ``fallback_pass``, never as the feature's effect).

The usual FEATURE-EFFECT window line (feature_effect), and ONCE per boot one verdict line ``FORMHP-SE5-DEVCOLLECT EFFECT`` after the first
``VERDICT_AFTER`` measured passes (report once per boot, no flood). Switch ``FLLIPER_FORMHP_SE5_EFFECT`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "se5-devcollect"
MIN_TOKENS = 2048           # formhp-pfwidth-1109 F-C (was 4096: the pass classes of the 7xa boots were 90/96 below it); FLLIPER_FORMHP_SE5_EFFECT_MIN_TOKENS overrides
#: the size classes of the card-time cells (tokens of the pass), lower bound inclusive
CLASSES: Tuple[Tuple[str, int], ...] = (("2048-3071", 2048), ("3072-4095", 3072), ("4096+", 4096))
PRIOR_MS_PER_1K = 61.0      # the ready-order host collect, 230v7t (collect 61 ms / 1k tokens over the >= 8k chunks)
GOAL_MS_PER_1K = 10.0       # the aim: queueing only (+ the round end's block)
VERDICT_AFTER = 8
_STATE: Dict[str, object] = {"passes": [], "said": False}



def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_SE5_EFFECT", "1")).strip().lower() not in ("0", "false", "no", "off")


def min_tokens() -> int:
    try:
        return max(1, int(str(os.environ.get("FLLIPER_FORMHP_SE5_EFFECT_MIN_TOKENS", "") or MIN_TOKENS).strip()))
    except ValueError:
        return MIN_TOKENS


def size_class(tokens: int) -> str:
    """The card-time cell of a pass: 2048-3071 / 3072-4095 / 4096+ ('' below the lowest bound)."""
    cls = ""
    for name, lo in CLASSES:
        if int(tokens) >= lo:
            cls = name
    return cls


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    m = f.samples.get("metric", [])
    c = f.counters
    p = lambda k: fe.fmt(fe.pct(f.samples.get(k, []), 0.5))  # noqa: E731
    extra = (f"passes={len(m)} fallback_passes={int(c.get('fallback_pass', 0))} small={int(c.get('small', 0))} host_collect_ms_per_1k_p50={fe.fmt(fe.pct(m, 0.5))} "
             f"p90={fe.fmt(fe.pct(m, 0.9))} end_wait_ms_p50={p('end_wait_ms')} tok_s_p50={p('tok_s')} fallback_share_p50={p('fallback_share')} "
             f"prior={PRIOR_MS_PER_1K:.0f}ms/1k goal={GOAL_MS_PER_1K:.0f}ms/1k")
    for name, _lo in CLASSES:   # formhp-pfwidth-1109 F-C: the card-time cells per size class (p50, n)
        mc, dc, wc = (f.samples.get(f"{k}_{name}", []) for k in ("moe_card_ms_per_ktok", "dense_card_ms_per_ktok", "window_wait_ms_per_ktok"))
        if mc or dc:
            extra += (f" class_{name}[n={len(mc)} moe_card_ms_per_ktok_p50={fe.fmt(fe.pct(mc, 0.5))} "
                      f"dense_card_ms_per_ktok_p50={fe.fmt(fe.pct(dc, 0.5))} window_wait_ms_per_ktok_p50={fe.fmt(fe.pct(wc, 0.5))}]")
    if not m:
        return "OK", f"no DEVCOLLECT pass of >= {min_tokens()} tokens in the window", extra
    p50 = fe.pct(m, 0.5)
    if p50 >= PRIOR_MS_PER_1K:
        return "HARM", f"host collect p50 {fe.fmt(p50)} ms per 1k tokens is no better than the ready-order prior {PRIOR_MS_PER_1K:.0f}", extra
    return "OK", f"host collect p50 {fe.fmt(p50)} ms per 1k tokens (prior {PRIOR_MS_PER_1K:.0f}, aim {GOAL_MS_PER_1K:.0f})", extra


def _reg() -> None:
    fe.register(NAME, "host_collect_ms_per_1k_tokens", GOAL_MS_PER_1K, None,
                cost="per_chunk_and_seat_one_stream_wait_+_copy_+_credit_queued_(python_~5-10_torch_ops),_one_event_block_at_the_round_end",
                lower_is_better=True, physics_src="ready-order host collect of 230v7t: 61 ms per 1k tokens", verdict_fn=_verdict)


def note_pass(tokens: int, wall_ms: float, collect_ms: float, end_wait_ms: float, chunks: int, fallback_chunks: int, *,
              moe_card_ms: Optional[float] = None, dense_card_ms: Optional[float] = None, host_tier_ms: float = 0.0,
              cold_ms: float = 0.0) -> str:
    """One host prefill pass at its PREFILLCLOCK end. Returns the once-per-boot verdict line when it is due ('' otherwise).
    formhp-pfwidth-1109 F-C: ``moe_card_ms`` / ``dense_card_ms`` (PREFILLCLOCK ``_split``; None = not resolved) book the card time per 1k tokens in the
    pass's size class, ``host_tier_ms`` / ``cold_ms`` (cold convert + compute) the wait inside the window: moe_card - host_tier - cold."""
    if not enabled():
        return ""
    try:
        _reg()
        if tokens < min_tokens():
            fe.count(NAME, "small")
            return ""
        if chunks <= 0:
            fe.count(NAME, "fallback_pass")
            return ""
        per_1k = (collect_ms + end_wait_ms) / (tokens / 1000.0)
        tok_s = tokens / (wall_ms / 1000.0) if wall_ms > 0 else 0.0
        share = fallback_chunks / float(chunks + fallback_chunks)
        fe.observe(NAME, per_1k)
        fe.observe(NAME, end_wait_ms, key="end_wait_ms")
        fe.observe(NAME, tok_s, key="tok_s")
        fe.observe(NAME, share, key="fallback_share")
        cls = size_class(tokens)
        if cls and moe_card_ms is not None and dense_card_ms is not None and tokens > 0:
            kt = tokens / 1000.0
            moe_k, dense_k = float(moe_card_ms) / kt, float(dense_card_ms) / kt
            wait_k = (float(moe_card_ms) - float(host_tier_ms) - float(cold_ms)) / kt
            fe.observe(NAME, moe_k, key=f"moe_card_ms_per_ktok_{cls}")
            fe.observe(NAME, dense_k, key=f"dense_card_ms_per_ktok_{cls}")
            fe.observe(NAME, wait_k, key=f"window_wait_ms_per_ktok_{cls}")
            _STATE.setdefault("card", {}).setdefault(cls, []).append((moe_k, dense_k, wait_k))   # type: ignore[union-attr]
        ps: List[Tuple[float, float, float, float]] = _STATE["passes"]  # type: ignore[assignment]
        ps.append((per_1k, end_wait_ms, tok_s, share))
        if not _STATE["said"] and len(ps) >= VERDICT_AFTER:
            _STATE["said"] = True
            med = lambda i: sorted(x[i] for x in ps)[len(ps) // 2]  # noqa: E731
            v = "OK" if med(0) < PRIOR_MS_PER_1K else "HARM"
            line = (f"FORMHP-SE5-DEVCOLLECT EFFECT verdict={v} passes={len(ps)} host_collect_ms_per_1k_p50={med(0):.1f} (prior {PRIOR_MS_PER_1K:.0f}, "
                    f"aim {GOAL_MS_PER_1K:.0f}) end_wait_ms_p50={med(1):.1f} tok_s_p50={med(2):.0f} fallback_share_p50={med(3):.2f} "
                    "(once per boot; the window line is FEATURE-EFFECT name=se5-devcollect)")
            for name, _lo in CLASSES:   # formhp-pfwidth-1109 F-C: the card-time cells of the first passes (class, n, moe / dense / window wait p50 ms per ktok)
                cs = _STATE.setdefault("card", {}).get(name)   # type: ignore[union-attr]
                if cs:
                    mid = lambda i, cs=cs: sorted(x[i] for x in cs)[len(cs) // 2]  # noqa: E731
                    line += (f" class_{name}[n={len(cs)} moe_card_ms_per_ktok_p50={mid(0):.1f} dense_card_ms_per_ktok_p50={mid(1):.1f} "
                             f"window_wait_ms_per_ktok_p50={mid(2):.1f}]")
            logger.info("%s", line)
            return line
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        logger.debug("se5 effect", exc_info=True)
    return ""


def parse_round_line(line: str) -> Tuple[int, int]:
    """(chunks, fallback_chunks) of a FORMHP-SE5-DEVCOLLECT round line."""
    kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
    try:
        return int(kv.get("chunks", "0")), int(kv.get("fallback_chunks", "0"))
    except ValueError:
        return 0, 0


def prefillclock_segment(round_line: str) -> str:
    """formhp-dcgate-1109: the ``devcollect=`` appendix of the FORMHP-PREFILLCLOCK line from the round's FORMHP-SE5-DEVCOLLECT line (``chunks=..,links=..,
    modes=..,dc_issue_ms=..,end_wait_ms=..``). The round line's ``issue_ms`` (host ms queueing the device collect) is booked as ``dc_issue_ms`` here: the
    PREFILLCLOCK head already carries ``issue_ms`` (the cold-stream issue bracket); two fields of one name made a reader that takes the LAST match report
    the device collect's ~48 ms as the cold issue. The standalone round line keeps its name."""
    seg = round_line.split(" ", 2)[2].replace(" ", ",")
    return "devcollect=" + ",".join(("dc_" + t if t.startswith("issue_ms=") else t) for t in seg.split(","))
