"""FEATURE-EFFECT pf1-v100-flag (formhp-pf1-1107): does the V100 route still cost the host thread of a prefill pass?

230v5k (11456-token pass, wall 3229 ms): the host's ``PeerBar1Mapping.set_flag`` copied a PAGEABLE word into the V100 window, which the
driver runs host-synchronous behind the compute stream -- put_flag 914 ms + ~290 ms of put_xfer + coll_flag ~160 ms = ~1350 ms of the pass
(1152 puts x 0.9-3.2 ms). The 3-card form (230ek) spent 0.1 ms in put_flag.

HYPOTHESIS: with the flag and the request put on the C++ put ring (one call, stream order, no host wait) and the consumed flag on the inbox
stream, the host thread spends at most ``PF1_PUT_MS_MAX`` (60 ms: the plan's put_flag <= 20 plus 1152 ring calls x <= 30 us) in
``put_flag + put_xfer`` and ``PF1_COLL_FLAG_MS_MAX`` (30 ms) in ``coll_flag`` per pass of >= 8k tokens (FORMHP-PFPY rank 0), and the pass
runs at >= ``PF1_TOK_S_SOLL`` (6648) tok/s (11k pass 3229 -> ~1900 ms). Metric = put_flag + put_xfer ms per >= 8k pass (the flag rides in
put_parts now, so put_flag alone is ~0 by construction and says nothing). NUTZENMASS = the pass's tok/s against the Soll (tokens / the
PFPY round wall; the PREFILLCLOCK line carries the prefix, which this clock does not know: judge a long prefix there).
Extras: put_flag / put_xfer / coll_flag p50, wall_ms and tok/s p50, consumed_wait_ms (the consumed flag's wait on the in-order route
stream, sampled; ``formhp_v100_host.CONSUMED_PROBE``), ring calls / fences / consumed-on-inbox (cumulative), ring fallbacks of THIS window.
HARM = a limit passed, tok/s p50 under the Soll, or a ring fallback inside the window (the delta since the previous window: an early
fallback while the C++ library still built in the background does not taint the rest of the boot).
Not booked: a pass under 8k tokens (counted), a boot without a V100 route (the 3-card form: nothing to judge). Switch
``FLLIPER_FORMHP_PF1_EFFECT`` (default on)."""

from __future__ import annotations

import os
from typing import Dict, Tuple

from flliper.srt import feature_effect as fe

NAME = "pf1-v100-flag"
ENV = "FLLIPER_FORMHP_PF1_EFFECT"
MIN_TOKENS = 8192
_LAST: Dict[str, int] = {"fallback_puts": 0, "fallback_flags": 0}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    _LAST.update(fallback_puts=0, fallback_flags=0)


def _vh():
    from flliper.srt.layers.moe import formhp_v100_host as vh

    return vh


def _stats() -> dict:
    try:
        return dict(_vh().PF1_STATS)
    except Exception:  # noqa: BLE001 -- an instrument
        return {}


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    vh = _vh()
    m = f.samples.get("metric", [])
    c = f.counters
    st = _stats()

    def p50(k: str) -> str:
        return fe.fmt(fe.pct(f.samples.get(k, []), 0.5))

    tok = f.samples.get("tok_s", [])
    cw = f.samples.get("consumed_wait_ms", [])
    extra = (f"passes={len(m)} small_passes={int(c.get('small', 0))} put_ms_p50={fe.fmt(fe.pct(m, 0.5))} put_ms_max={fe.fmt(max(m) if m else 0.0)} "
             f"put_flag_ms_p50={p50('put_flag_ms')} put_xfer_ms_p50={p50('put_xfer_ms')} coll_flag_ms_p50={p50('coll_flag_ms')} "
             f"coll_flag_ms_max={fe.fmt(max(f.samples.get('coll_flag_ms', [0.0])))} wall_ms_p50={p50('wall_ms')} tok_s_p50={fe.fmt(fe.pct(tok, 0.5))} "
             f"consumed_wait_ms_p50={fe.fmt(fe.pct(cw, 0.5))} consumed_wait_ms_max={fe.fmt(max(cw) if cw else 0.0)} (n={len(cw)}) "
             f"ring_puts={st.get('ring_puts', 0)} ring_flags={st.get('ring_flags', 0)} fences={st.get('fences', 0)} "
             f"consumed_inbox={st.get('consumed_inbox', 0)} fallback_puts_window={int(c.get('fallback_puts', 0))} "
             f"fallback_flags_window={int(c.get('fallback_flags', 0))} limits=put_flag+put_xfer<={vh.PF1_PUT_MS_MAX:.0f},"
             f"coll_flag<={vh.PF1_COLL_FLAG_MS_MAX:.0f}ms,tok_s>={vh.PF1_TOK_S_SOLL:.0f}")
    fb = int(c.get("fallback_puts", 0)) + int(c.get("fallback_flags", 0))
    if fb:
        return "HARM", (f"the V100 route ran {fb} host-synchronous copies in this window (ring fallback) -- the cause is in the FORMHP-PF1 / "
                        "PFCPP warnings"), extra
    if not m:
        return "OK", f"no pass of >= {MIN_TOKENS} tokens in the window", extra
    p90 = fe.pct(m, 0.9)
    c90 = fe.pct(f.samples.get("coll_flag_ms", []), 0.9)
    t50 = fe.pct(tok, 0.5)
    bad = []
    if p90 > vh.PF1_PUT_MS_MAX:
        bad.append(f"put_flag+put_xfer p90 {fe.fmt(p90)} ms (limit {vh.PF1_PUT_MS_MAX:.0f})")
    if c90 > vh.PF1_COLL_FLAG_MS_MAX:
        bad.append(f"coll_flag p90 {fe.fmt(c90)} ms (limit {vh.PF1_COLL_FLAG_MS_MAX:.0f})")
    if tok and t50 < vh.PF1_TOK_S_SOLL:
        bad.append(f"prefill p50 {fe.fmt(t50)} tok/s (Soll {vh.PF1_TOK_S_SOLL:.0f}; the prefix is in FORMHP-PREFILLCLOCK)")
    if bad:
        return "HARM", "; ".join(bad) + f" per >= {MIN_TOKENS}-token pass", extra
    return "OK", (f"put_flag+put_xfer p90 {fe.fmt(p90)} ms, coll_flag p90 {fe.fmt(c90)} ms, {fe.fmt(t50)} tok/s per >= {MIN_TOKENS}-token pass"), extra


def _reg() -> None:
    vh = _vh()
    fe.register(NAME, "put_flag_plus_put_xfer_ms_per_pass", vh.PF1_PUT_MS_MAX, 0.1, cost="a_ring_call_per_put_(~10-30us_of_driver_time)",
                lower_is_better=True, physics_src="3-card form 230ek: put_flag 0.1 ms per pass", verdict_fn=_verdict)


def _book_fallbacks() -> None:
    """The ring fallbacks since the previous call -> counters of THIS window (a window starts clean; M2)."""
    st = _stats()
    for k in ("fallback_puts", "fallback_flags"):
        d = int(st.get(k, 0)) - _LAST[k]
        _LAST[k] = int(st.get(k, 0))
        if d > 0:
            fe.count(NAME, k, float(d))


def note_round(*, role: str, tokens: int, put_flag_ms: float, coll_flag_ms: float, put_xfer_ms: float, wall_ms: float = 0.0) -> None:
    """One FORMHP-PFPY round of the host (called from PfPyClock.end)."""
    if not enabled() or role != "host":
        return
    try:
        vh = _vh()
        if not vh.PF1_STATS.get("routes"):
            return  # no V100 route: the 3-card form, nothing to judge
        _reg()
        _book_fallbacks()
        for ms in vh.CONSUMED_PROBE.take():
            fe.observe(NAME, float(ms), key="consumed_wait_ms")
        if int(tokens) < MIN_TOKENS:
            fe.count(NAME, "small")
            return
        fe.observe(NAME, float(put_flag_ms) + float(put_xfer_ms))
        fe.observe(NAME, float(put_flag_ms), key="put_flag_ms")
        fe.observe(NAME, float(put_xfer_ms), key="put_xfer_ms")
        fe.observe(NAME, float(coll_flag_ms), key="coll_flag_ms")
        if wall_ms and wall_ms > 0.0:
            fe.observe(NAME, float(wall_ms), key="wall_ms")
            fe.observe(NAME, float(tokens) / float(wall_ms) * 1000.0, key="tok_s")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
