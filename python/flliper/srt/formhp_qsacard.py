# SPDX-License-Identifier: Apache-2.0
"""formhp-qsacard-1110: the CARD time of the QSA indexer in a prefill round -- instrument + FEATURE-EFFECT ``qsa-indexer-card`` (decision-free).

Question (desk note indexer-zeit-prefill-1110, logs 7xc4d / 7xc4): the attention card ms of a prefill chunk (``attn_stage`` / ``attn_launch`` of FORMHP-PREFILLCLOCK)
rise +1.35 ... +2.0 ms per 1k chunk tokens with the prefix. Is that rise in the INDEXER (it scores the whole 1/4-compressed prefix) or in the capped attention (<= 2051 rows
per query)? Until now the only indexer figure was ``breaks=...qsa:ms/n``: the HOST ms around ``_pf_qsa_topk`` (an asynchronous launch -- flat in the prefix, 12-34 ms).

What this adds: a CUDA-event pair around the indexer call (``attn_layer._compute_qsa_topk_indices``) at BOTH places it runs in a prefill --
``formhp_pfgraph._pf_qsa_topk`` (the eager break of the replayed body) and ``qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention`` (the eager branch: chunks >= 2048 tokens
run no graph). The pairs are resolved WITHOUT a wait point, the pattern of ``formhp_kvstream.take_attn_stage``: only pairs whose end event already completed
(``query()``) are read, an unfinished one is left out (an undercount, never a wait). No synchronize, no ``.item()``, no host read of a device value: the round path pays
two ``Event.record`` calls per indexer call and nothing else. A pair is never recorded while a CUDA graph is being captured (``is_current_stream_capturing``) nor outside an
extend forward (the decode path of the same branch).

Output (rank 0 only, in the FORMHP-PREFILLCLOCK line, spliced by ``formhp_worker_forward`` right after ``take_attn_stage`` so the round's staged depth is known):
  ``breaks=...,qsa_card:MS/N``  MS = card ms of the round's indexer calls (events start -> end on the compute stream, summed over the layers), N = pairs resolved
  ``qsa_card_ev=DONE/TOTAL``    pairs resolved / pairs recorded this round (DONE < TOTAL: the card was still busy at the take -- the round's figure is a lower bound)
FEATURE-EFFECT ``qsa-indexer-card``: per prefix band (<32k, 32-96k, 96-160k, >160k; k = 1000 tokens; prefix = ``attn_prefix`` - tokens of the round, the code's own convention,
formhp_cold_stream.py "the pass's REAL prefix is attn_prefix - tokens") p50 / p90 of the card ms per 1k chunk tokens (``ms1k``) and of the round's card ms (``ms``), n, plus
``slope_ms1k_per_100k`` (the p50 of the highest populated band minus the lowest, per 100k of prefix between their prefix medians): the rise with the prefix, read straight
off the line. Booked only for rounds of >= 2048 tokens whose pairs ALL resolved (a partial round is counted: ``partial``), and whose staged depth is known (``noprefix``).

Caveat (the same as every event pair on the card): the span is stream time from the start event to the end event -- the indexer's kernels PLUS any gap while the host was
late launching them. For the eager chunks (>= 2048 tokens) the launches are far ahead of the card, so the gap is small; a host-bound round shows up as a high ms with a
flat card (compare ``qsa:`` host ms of the same line).

``FLLIPER_FORMHP_QSACARD=0`` switches the instrument off (default ON)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "qsa-indexer-card"
ENV = "FLLIPER_FORMHP_QSACARD"
#: pairs held between two takes (a round has ~layers of them; the cap keeps a forward outside the clock bounded)
CAP = 4096
#: a round under this many tokens is in the line but not in the FEATURE-EFFECT (a small chunk's figure is the indexer's fixed cost, not its slope)
MIN_TOKENS = 2048
#: prefix band edges, tokens (k = 1000, as the desk analysis bands)
BAND_EDGES: Tuple[Tuple[int, str], ...] = ((32000, "lt32k"), (96000, "32_96k"), (160000, "96_160k"))
BAND_LAST = "gt160k"
BANDS: Tuple[str, ...] = tuple(b for _e, b in BAND_EDGES) + (BAND_LAST,)

#: (start, end) event pairs of the indexer calls since the last take
_Q: List[Tuple[Any, Any]] = []
#: nemochonk-1219 (p10): the deepest context a measured call of the round named itself (``begin(n_ctx=)``) -- the round's depth for a caller that has
#: no staged extend behind it (``formhp_kvstream.ATT_LAST`` n_max is 0 with the K/V on the card); 0 = no call named one
_CTX: List[int] = [0]


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def band_of(prefix: int) -> str:
    for edge, name in BAND_EDGES:
        if prefix < edge:
            return name
    return BAND_LAST


def begin(h: Any, fb: Any = None, n_ctx: int = 0) -> Optional[Any]:
    """Record the start event of one indexer call on the current stream; None = not measured (off, CPU, capture, not an extend forward, buffer full).
    ``n_ctx`` > 0 = the positions this call scores (the take reads the deepest of the round as its depth when the staged extend names none).
    Never raises, never waits."""
    try:
        if not enabled() or not getattr(h, "is_cuda", False) or len(_Q) >= CAP:
            return None
        import torch

        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        mode = getattr(fb, "forward_mode", None)
        if mode is not None and not mode.is_extend():
            return None
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        if int(n_ctx) > _CTX[0]:
            _CTX[0] = int(n_ctx)
        return e0
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        return None


def end(e0: Optional[Any]) -> None:
    """Record the end event of the call ``begin`` opened and queue the pair; no-op for None. Never raises, never waits."""
    if e0 is None:
        return
    try:
        import torch

        e1 = torch.cuda.Event(enable_timing=True)
        e1.record()
        _Q.append((e0, e1))
    except Exception:  # noqa: BLE001
        pass


def discard() -> None:
    """Drop the pairs of forwards outside the clock (called at layer 0 of a clocked round, next to ``take_attn_stage(emit=False)``)."""
    del _Q[:]
    _CTX[0] = 0


def take(tokens: int, n_max: int = 0) -> Tuple[str, str]:
    """``(qsa_card:MS/N, qsa_card_ev=DONE/TOTAL)`` of the pairs since the last take ('' , '' = none recorded), zeroed. Card ms only from pairs whose end
    event already completed (``query()``): no wait is ever added. Feeds FEATURE-EFFECT ``qsa-indexer-card``."""
    pend = list(_Q)
    del _Q[:]
    own, _CTX[0] = int(_CTX[0]), 0
    if not pend:
        return "", ""
    ms = 0.0
    done = 0
    for e0, e1 in pend:
        try:
            if e1.query():
                ms += float(e0.elapsed_time(e1))
                done += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    kind = f"qsa_card:{ms:.1f}/{done}" if done else "qsa_card:-/0"
    _book(int(tokens), max(int(n_max), own), ms, done, len(pend))
    return kind, f"qsa_card_ev={done}/{len(pend)}"


def splice(breaks_and_stage: str, kind: str, ev: str) -> str:
    """Put ``kind`` into the ``breaks=`` list of the round's extra text (or open one) and ``ev`` after it; text unchanged for an empty ``kind``."""
    if not kind:
        return breaks_and_stage
    parts = breaks_and_stage.split(" ") if breaks_and_stage else []
    for i, p in enumerate(parts):
        if p.startswith("breaks="):
            parts[i] = p + "," + kind
            break
    else:
        parts.insert(0, "breaks=" + kind)
    out = " ".join(parts)
    return (out + " " + ev).strip() if ev else out


# ---------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT qsa-indexer-card
# ---------------------------------------------------------------------------------------------------------------------------
def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    cells: List[str] = []
    pts: List[Tuple[float, float, str]] = []  # (prefix p50, ms1k p50, band) of the populated bands
    for b in BANDS:
        m1 = f.samples.get("ms1k:" + b, [])
        if not m1:
            cells.append(f"{b}[n=0]")
            continue
        mm = f.samples.get("ms:" + b, [])
        pf = f.samples.get("pfx:" + b, [])
        cells.append(f"{b}[n={f.seen.get('ms1k:' + b, len(m1))},ms1k_p50={fe.fmt(fe.pct(m1, 0.5))},ms1k_p90={fe.fmt(fe.pct(m1, 0.9))},"
                     f"ms_p50={fe.fmt(fe.pct(mm, 0.5))},ms_p90={fe.fmt(fe.pct(mm, 0.9))},prefix_p50={fe.pct(pf, 0.5):.0f}]")
        pts.append((fe.pct(pf, 0.5), fe.pct(m1, 0.5), b))
    slope = "-"
    if len(pts) >= 2 and pts[-1][0] > pts[0][0]:
        slope = fe.fmt((pts[-1][1] - pts[0][1]) / ((pts[-1][0] - pts[0][0]) / 100000.0))
    extra = (" ".join(cells) + f" slope_ms1k_per_100k={slope} partial={int(c.get('partial', 0))} noprefix={int(c.get('noprefix', 0))} "
             f"small={int(c.get('small', 0))} (card ms of the indexer calls per 1k chunk tokens by prefix band; k=1000; rounds >= {MIN_TOKENS} tokens, every pair resolved)")
    if not pts:
        return "OK", f"no resolved round of >= {MIN_TOKENS} tokens with a known prefix in the window", extra
    return "OK", f"indexer card ms per 1k chunk tokens by prefix band, slope {slope} ms per 100k prefix (an instrument: no target)", extra


def _reg() -> None:
    fe.register(NAME, "indexer_card_ms_per_1k_chunk_tokens", 0.0, None, cost="two_cuda_event_records_per_indexer_call_no_wait_no_sync_resolved_by_query_at_the_round_take",
                lower_is_better=True, physics_src="none: an instrument (the question is the slope with the prefix, not a level)", verdict_fn=_verdict, main_key="ms1k:*")


def _book(tokens: int, n_max: int, ms: float, done: int, total: int) -> None:
    try:
        if not enabled():
            return
        _reg()
        if done != total:
            fe.count(NAME, "partial")
            return
        if tokens < MIN_TOKENS:
            fe.count(NAME, "small")
            return
        if n_max <= 0:
            fe.count(NAME, "noprefix")
            return
        prefix = max(0, n_max - tokens)
        b = band_of(prefix)
        fe.observe(NAME, ms / (tokens / 1000.0), key="ms1k:" + b)
        fe.observe(NAME, ms, key="ms:" + b)
        fe.observe(NAME, float(prefix), key="pfx:" + b)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def reset_for_tests() -> Dict[str, Any]:
    del _Q[:]
    _CTX[0] = 0
    return {}
