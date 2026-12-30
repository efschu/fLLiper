"""FEATURE-EFFECT pf2-prefill (formhp-pf2-1107, PF2a): does the prefill run as a micro-batch pipeline without a VRAM lease -- and how fast?

230v5k/5r: a long prompt LEASED ~12 GiB of host expert slots (the 5090 kept 23 of ~100 slots per layer), the lease itself caused a 12.8 GiB cold stream,
a 389 ms refill and a ~2 min cold decode; LAYERPF was asked after the lease had widened the chunk past T* (34 x chunk_hides_stream, 0 x use=1). Prefill
3700-4070 tok/s at 9-12k passes.

HYPOTHESIS (plan "PF2", PF1 + PF2a): with the decision BEFORE the lease, a fixed room of ~2 GiB (``FLLIPER_FORMHP_PF2_GIVE_MIB``) and the LAYERPF wavefront
of 3-4 micro-batches, every card computes at once (the 5090 the dense part of micro-batch k+1 while the partners compute the experts of k); the LEASE stream is
gone, but the windows are STREAM-ALL passes (>= stream_all_min rows, the wavefront needs it): the CPU-tier experts still stream to the 5090 once per window
(A2 review) -- the bytes are named in the extras: a 11k pass costs ~1.9 s instead of 3.2 s (-1.3 s per 11k pass), prefill > 5000 tok/s on every pass size and >= 9000 tok/s at 16k.
METRIC = prefill tok/s of a pass (tokens / FORMHP-PFPY round wall), judged per size class against the Soll (design numbers of the plan, not measured):
4k-8k >= 5000, 8k-12k >= 5000, 12k+ >= 9000 tok/s. HARM = a class p50 under its Soll, or a FALLBACK (the wavefront could not take the window in the fixed
room: the lease as before) in the window. Extras: passes and tok/s p50 per class, pipelined passes (a window was cut) against leased ones, the decisions
(use / reasons), the room caps applied. NO_EFFECT = no pipelined pass in the window (fefix-1109). Not booked: a pass under 4k tokens. Switch ``FLLIPER_FORMHP_PF2_EFFECT`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "pf2-prefill"
ENV = "FLLIPER_FORMHP_PF2_EFFECT"
MIN_TOKENS = 4096
#: MEASURED GiB the host card streamed (FORMHP-PREFILLCLOCK cold_mib) in a pipelined pass: the goal is 0 (the 5090 streams no experts); above this a pipelined pass is HARM
STREAMED_GIB_SOLL = 0.1
#: (upper bound of the class in tokens, name, Soll tok/s)
CLASSES = ((8192, "4k-8k", 5000.0), (12288, "8k-12k", 5000.0), (1 << 60, "12k+", 9000.0))
_STATE: Dict[str, Any] = {"said": False, "pipelined": False, "clock_pipelined": False, "win_rows": 0, "gib_win": 0.0}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    _STATE.update(said=False, pipelined=False, clock_pipelined=False, win_rows=0, gib_win=0.0)


def class_of(tokens: int) -> Tuple[str, float]:
    for hi, name, soll in CLASSES:
        if int(tokens) < hi:
            return name, soll
    return CLASSES[-1][1], CLASSES[-1][2]


def on_line(give_mib: int) -> str:
    return (f"FORMHP-PF2 ON: prefill of a long prompt as a micro-batch pipeline without a VRAM lease (the windows are STREAM-ALL passes: CPU-tier experts still stream "
            f"to the 5090 once per window, priced and counted) -- decision before the lease, only with PF1 carrying the V100 flag, room fixed at {give_mib} MiB, "
            "LAYERPF wavefront of 3-4 micro-batches (all cards compute at once), x4 V100 prefill rows compact; FLLIPER_FORMHP_PF2=0 = the lease; "
            "measured by FEATURE-EFFECT pf2-prefill: prefill tok/s per pass size against the Soll (4k-12k >= 5000, 12k+ >= 9000), FORMHP-PREFILLCLOCK / "
            "FORMHP-PFPY run as before")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    parts, bad = [], []
    for _hi, name, soll in CLASSES:
        v = f.samples.get("tok_s:" + name, [])
        if not v:
            continue
        p50 = fe.pct(v, 0.5)
        parts.append(f"{name}[n={len(v)} tok_s_p50={fe.fmt(p50)} soll={soll:.0f}]")
        if p50 < soll:
            bad.append(f"{name} p50 {fe.fmt(p50)} tok/s (Soll {soll:.0f})")
    dec = {k[len('decision_'):]: int(n) for k, n in c.items() if k.startswith("decision_")}
    extra = (" ".join(parts) or "no pass >= 4k tokens") + f" pipelined_passes={int(c.get('pipelined', 0))} stream_gib_est={float(c.get('stream_gib_est', 0.0)):.1f} leased_passes={int(c.get('leased', 0))} " \
        f"decisions={','.join(f'{k}:{n}' for k, n in sorted(dec.items())) or '-'} fallbacks={int(c.get('fallback', 0))}"
    sg = f.samples.get("streamed_gib", [])
    # formhp-fefix-1109 (V74): the triggering event is a PIPELINED pass (a window was cut / a pipelined pass's streamed bytes were measured). Without
    # one the pipeline did not run in this window: the passes took the lease path (the tok/s are that path's speed, not a price of PF2) -- that is
    # NO_EFFECT, not HARM; a fallback with no pipelined pass beside it is the same reading (the extras keep leased_passes / fallbacks).
    if not int(c.get("pipelined", 0)) and not sg:
        return "NO_EFFECT", (f"no pipelined pass in the window: {int(c.get('leased', 0))} pass(es) ran the lease path, {int(c.get('fallback', 0))} fell back "
                             "to it (the tok/s are the lease path's, not PF2's)"), extra
    if sg:
        extra += f" streamed_gib_measured[n={len(sg)} p50={fe.fmt(fe.pct(sg, 0.5))} max={fe.fmt(max(sg))} soll<={STREAMED_GIB_SOLL}] (host card cold h2d bytes per pipelined pass, FORMHP-PREFILLCLOCK cold_mib)"
        if fe.pct(sg, 0.5) > STREAMED_GIB_SOLL:
            return "HARM", (f"the 5090 streamed experts in pipelined passes: p50 {fe.fmt(fe.pct(sg, 0.5))} GiB per pass (Soll 0 -- the windows are stream-all passes of the "
                            "CPU-tier experts the fixed room displaced; see FORMHP-PF2 plan stream_gib)"), extra
    if int(c.get("fallback", 0)):
        return "HARM", f"{int(c.get('fallback', 0))} pass(es) fell back to the lease (the wavefront found no window in the fixed room)", extra
    if bad:
        return "HARM", "; ".join(bad), extra
    if not parts:
        return "OK", "no pass of >= 4096 tokens in the window", extra
    return "OK", "prefill tok/s p50 at or above the Soll in every size class", extra


def _reg() -> None:
    fe.register(NAME, "prefill_tok_s_per_pass", 5000.0, None, cost="a_cost_model_call_per_long_prompt_(host_arithmetic)", lower_is_better=False,
                physics_src="plan 5k: 5090 dense ~20k tok/s alone; PF1+PF2a 9.5k at 16k (design numbers)", verdict_fn=_verdict, main_key="tok_s:*")


def note_decision(v: Any) -> None:
    """One ``ChunkFit.pipeline_decide`` verdict (use / reason)."""
    if not enabled():
        return
    try:
        _reg()
        if not _STATE["said"]:
            _STATE["said"] = True
            logger.info("%s", on_line(int(getattr(v, "give_mib", 0) or 0)))
        fe.count(NAME, "decision_" + ("use" if v.use else str(v.reason)))
        if v.use:
            _STATE["win_rows"] = int(getattr(v, "window_rows", 0) or 0)
            _STATE["gib_win"] = float(getattr(v, "stream_gib", 0.0) or 0.0) / max(1, int(getattr(v, "windows", 1) or 1))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_pass_plan(width: int, cut: bool) -> None:
    """The pass's final width and whether LAYERPF cut it into micro-batches (a window was forced)."""
    _STATE["pipelined"] = bool(cut)
    _STATE["clock_pipelined"] = bool(cut)


def note_fallback(why: str) -> None:
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "fallback")
        fe.count(NAME, "fallback_" + str(why))
    except Exception:  # noqa: BLE001
        pass


def note_streamed(*, tokens: int, cold_bytes: int, cold_experts: int = 0) -> None:
    """The host's FORMHP-PREFILLCLOCK end of a pass: the bytes its card MEASURED streaming (not an estimate). For a pipelined pass this is the
    proof line of the goal: ``FORMHP-PF2 pass ... streamed_gib=`` (0.00 = no expert flowed to the 5090)."""
    if not enabled():
        return
    try:
        piped = bool(_STATE["clock_pipelined"])
        _STATE["clock_pipelined"] = False
        if not piped or int(tokens) < MIN_TOKENS:
            return
        _reg()
        gib = float(cold_bytes) / float(1 << 30)
        fe.observe(NAME, gib, key="streamed_gib")
        logger.info("FORMHP-PF2 pass tokens=%d streamed_gib=%.2f cold_experts=%d (MEASURED: the host card's cold h2d bytes of this pipelined pass; Soll <= %.1f -- "
                    "0.00 means no expert flowed to the 5090)", int(tokens), gib, int(cold_experts), STREAMED_GIB_SOLL)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_round(*, role: str, tokens: int, wall_ms: float) -> None:
    """One FORMHP-PFPY round of the host (called beside formhp_pf1_effect.note_round)."""
    if not enabled() or role != "host" or int(tokens) < MIN_TOKENS or wall_ms <= 0.0:
        return
    try:
        _reg()
        name, _soll = class_of(int(tokens))
        fe.observe(NAME, float(tokens) / float(wall_ms) * 1000.0, key="tok_s:" + name)
        fe.count(NAME, "pipelined" if _STATE["pipelined"] else "leased")
        if _STATE["pipelined"] and int(_STATE["win_rows"]) > 0:
            # A2: the pipeline's windows are stream-all passes -- the CPU-tier bytes they move to the 5090 (estimate: windows x the tier's GiB)
            fe.count(NAME, "stream_gib_est", -(-int(tokens) // int(_STATE["win_rows"])) * float(_STATE["gib_win"]))
        _STATE["pipelined"] = False
    except Exception:  # noqa: BLE001
        pass
