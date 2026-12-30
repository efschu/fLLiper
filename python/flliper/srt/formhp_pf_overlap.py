# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: two token ranges of one chunk in a wavefront over the layers (formhp-pfovl-1026, FORMHP-PFOVERLAP).

Finding (formb51/52/53, FORMHP-PREFILLCLOCK + FORMHP-PREFILLBW): every MoE layer of a prefill chunk was a strict ping-pong. The
5090 ran attention/dense of layer l while both 3080s waited for their requests (peer wait 1083 of 1720 ms per 4160-token
chunk; formb53 after the non-blocking peer flags, 16064 tokens: peer wait 2939 of 3523 ms, resident 635 ms), then the 3080s
ran the layer's experts while the 5090 waited for their partials (host collect 833 ms; formb52 1861 of 2885 ms; formb53
2241-2378 of 3540 ms, dense_card 1348-1393 ms, peer_late in 48 of 48 windows). The host's own cold stream is already hidden
(formb52 wait_copy 7-12 ms, formb53 9-28 ms per chunk): the copy is not the critical path, the ping-pong is.

What this module does -- the micro-batch overlap of DeepSeek's two-batch overlap (``batch_overlap/two_batch_overlap.py``,
upstream sglang, Apache-2.0), cut to Form B's exchange:

* the chunk's tokens are cut into two CONSECUTIVE ranges of the same request, A = [0, m) and B = [m, T), with m a multiple of
  the exchange's ``prefill_sub_chunk_rows``. A and B run the model's layer loop each with its own forward batch (A = a chunked
  prefill chunk of m tokens, B = the next chunk with prefix + m), its own attention backend instance and its own PLE batch;
* the two layer loops run as two strictly alternating threads (:class:`Wavefront`: one runs, the other waits -- a coroutine
  pair, no concurrency), switching only at the MoE window:

      host thread:  dense(A,l) | put A(l) | dense(B,l) | window(l): host MoE + put B + collect A -> hand-off |
                    dense(A,l+1) | put A(l+1) | ... collect B(l) | dense(B,l+1) | ...
      3080s:                     MoE A(l) .............. MoE B(l) .......................... MoE A(l+1) ...

  so the 3080s compute A's experts while the 5090 runs B's attention/dense and B's experts while it runs A's next layer;
* EXACT by construction. Per layer A's attention writes its KV, A's GDN / short-conv / PLE-conv states end at token m, and only
  then B's layer runs and reads them -- the order of two chunked-prefill chunks, which the scheduler produces anyway at chunk size
  m. Nothing of layer l+1 of A reads B. The MoE window itself is ONE protocol window of T rows (the peers are unchanged): A's
  sub-chunks are its first chunks, put early; the host tier, the cold stream and the peers compute every row exactly as in the
  unsplit window (same sub-chunk bounds, same summation order), so the MoE output is bit-identical to the sequential window.
  Proof on the CPU: ``test/registered/unit/formhp/test_formhp_pfovl_1026.py`` (real host + peer runtimes over the fake fabric,
  causal recurrent toy layers; interleaved == sequential, bitwise);
* the protocol rule that keeps it safe (the one the sequential window had implicitly): chunk k of window l+1 is put only once
  every chunk of window l on slot ``k % buffer_depth`` was collected -- then both the peers' request slot and the host's partial
  slot of that parity are free, as before. Chunks whose slot is not free yet are put from B's collect loop of window l, right
  after the freeing collect (``FormhpHostRuntime._pfo_flush``).

A chunk or window the overlap cannot take runs as before, NAMED: ``FORMHP-PFOVERLAP FALLBACK reason=...`` (once per reason, then
sampled with the running count). The cut itself is checked on the host before any child backend or kernel sees it
(formhp-wavefix-1026, :func:`split_violation`: rows / cu_seqlens, prefixes and B's initial state, one state slot, the mamba
radix track in range): a violation is ``reason=meta:<invariant>`` with its numbers, a track the cut cannot reproduce is
``reason=track_parent|track_aligned_mid|track_grid`` (:func:`track_plan`). A window inside a wavefront round that cannot put A early (``join``) hands A its rows after the
whole window -- still exact, without overlap; counted per round in the FORMHP-PFOVERLAP line.

Instrument (one line per prefill round on the host): ``FORMHP-PFOVERLAP rank=0 round=N mode=wavefront|sequential tokens=T
a_rows=m ... overlap_ms host_idle_ms peer_idle_ms h2d_ms h2d_hidden_ms h2d_exposed_ms``, see :class:`OverlapClock`.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import functools
import logging
import math
import os
import queue
import threading
import time
from collections import Counter, deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFOVERLAP"
#: fallbacks of one reason are logged the first time and then every this many times (with the running count)
FALLBACK_LOG_EVERY = 256
#: a child waiting for the baton longer than this names the hang (the exchange's own deadlines are ~10 s per wait)
SWITCH_DEADLINE_S = 600.0

__all__ = ["MARK", "Wavefront", "WavefrontAborted", "SplitWindow", "RangePart", "range_cuts", "OverlapClock", "enabled", "a_chunks", "range_chunks", "build_children_k", "build_children_multi_k", "fallback",
           "RangePolicy", "range_policy", "reset_range_policy",
           "fallback_counts", "current", "build_children", "ForwardBatchSplitRefused", "set_backend_factory",
           "child_backends", "batch_refusal", "track_plan", "gdn_track_target", "split_violation",
           "ChildPool", "child_pool", "max_ranges", "max_children", "cublas_booking_mib", "cublas_children_mib",
           "prepare_children", "prewarm_at_construction",
           "FIELD_CLASSES", "field_class", "unclassified_fields", "fields_census", "note_fields", "reset_fields_census"]


def enabled() -> bool:
    """``FLLIPER_FORMHP_PF_OVERLAP`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_OVERLAP.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def a_chunks(n_chunks: int, depth: int, rows: int = 0, sub_rows: int = 0) -> int:
    """Sub-chunks of range A for a window of ``n_chunks`` sub-chunks: ``FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS`` or
    ``min(depth, n_chunks // 2)``; always leaves B at least one sub-chunk. 0 = the window cannot be split.

    nemochonk-1223, ``FLLIPER_FORMHP_PF_OVERLAP_SHORT_A=1``: with ``rows`` (the window's rows in sub-chunks of ``sub_rows``) A is never the longer range. While the partners compute B, the 5090 prepares A's next layer: the longer A and the
    shorter B, the longer they wait for a layer's first request. Device, run 10 of 23.12., passes of 13 800 to 14 464 rows: A 6 144 / B 7 900 rows 129 ms a pass, A 8 192 / B 6 200 264 ms, both waits
    together 221 against 305 ms. A last sub-chunk of 128 rows (14 464 = 7 x 2 048 + 128) had moved the cut by a whole one.

    qwen-1224, the default since 26.12. (qwen-1226: -2.1 and -1.9 % a row over the 13 passes of a prompt of 200 000 tokens, bea1fae7ff): the sub-chunk boundary nearest the middle, however full the last one is. Those waits were of two widths, not of one width cut twice. One prompt on
    the Qwen: eight passes of 16 384 rows, 4 + 4 sub-chunks, 1 552 to 1 671 ms on the card, the four behind them (16 320 rows, 3 + 5) 1 773 to 1 812, some 100 ms above what the
    depth adds. Five sub-chunks keep a 3080 busy for 17 ms a layer, the 5090 needs 13 for its own experts and A's three. The even widths (FORMHP-CHUNK-EVEN) end a little below a full sub-chunk, so
    every pass of 4, 6 or 8 of them was cut 1 + 3, 2 + 4 or 3 + 5."""
    want, short_a = 0, False
    try:
        from flliper.srt.environ import envs

        want, short_a = int(envs.FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS.get()), bool(envs.FLLIPER_FORMHP_PF_OVERLAP_SHORT_A.get())
    except Exception:  # noqa: BLE001
        want = 0
    if want <= 0:
        want = min(int(depth), int(n_chunks) // 2)
        if short_a and want > 1 and 0 < int(rows) < 2 * want * int(sub_rows):
            want -= 1
    return max(0, min(want, int(n_chunks) - 1))



def _auto_ceiling(n: int) -> int:
    """The formhp-pfpipe-1027 auto rule (2 ranges below 4 sub-chunks, 3 from 4, 4 from 8): with the adaptive rule the CEILING K
    may climb to, with ``FLLIPER_FORMHP_PF_RANGES_ADAPT=0`` the K itself."""
    return 2 if n < 4 else (3 if n < 8 else 4)


class RangePolicy:
    """formhp-pfhost-1028 F2: how many token ranges a wavefront chunk runs as, from THIS boot's FORMHP-PFOVERLAP rounds.

    Finding (formb135, no load, chunks >= 8k): auto 3-4 ranges 4748 tok/s, host-thread time not covered 1024 ms per chunk,
    handoff 886 ms; 2 ranges 5260 tok/s, 561 ms, handoff 436 ms. Every range beyond 2 cost ~225 ms handoff per 11k chunk and
    bought nothing (the 3080s waited 78-84 % either way: the host thread is the long pole, and each extra range is one more
    hand-off on it).

    THE RULE: K = 2. K + 1 only when the measured rounds show that one more range costs less hand-off than it saves idle:
    ``handoff(K+1) - handoff(K) < (host_idle + peer_idle)(K) - (host_idle + peer_idle)(K+1)``, each the mean per 1000 tokens of
    the last :attr:`WINDOW` wavefront rounds that ran with that K (at least :attr:`MIN_SAMPLES` each); climbs while that holds,
    never above the old auto rule's K for the chunk (:func:`_auto_ceiling`). To have K + 1 measured at all, one round in
    ``FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY`` observed rounds runs with K + 1 (a probe; 0 = never probe, K stays 2).

    v100-1224: nobody probes by default (K = 2), and a round whose K somebody SET is none of the rule's (:func:`ranges_set`): its figure is waiting, and less of it is not a faster pass -- the 5090 works at its
    power limit there, what it no longer waits it computes at a lower clock.

    Deterministic between two observed rounds: :meth:`choose` reads the state, only :meth:`observe` (one per FORMHP-PFOVERLAP
    line) moves it -- two calls of :func:`range_cuts` for one chunk agree. Host-local by design: the cuts exist only on the
    host (the 3080s serve per sub-chunk and never see K)."""

    WINDOW = 8
    MIN_SAMPLES = 2

    def __init__(self, probe_every: Optional[int] = None):
        self._probe_every = probe_every
        self.hist: Dict[int, "deque[Tuple[float, float]]"] = {}
        self.since_probe = 0
        self.chosen = 2
        self.last_kind = "auto2"
        self.changes = 0

    def probe_every(self) -> int:
        if self._probe_every is not None:
            return int(self._probe_every)
        try:
            from flliper.srt.environ import envs

            return int(envs.FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY.get())
        except Exception:  # noqa: BLE001 -- bare unit context: the default
            return 0

    def observe(self, k: int, tokens: int, handoff_ms: float, host_idle_ms: float, peer_idle_ms: float) -> None:
        """One wavefront round of ``k`` ranges (its FORMHP-PFOVERLAP figures)."""
        k, tokens = int(k), int(tokens)
        if k < 2 or tokens <= 0:
            return
        per = 1000.0 / float(tokens)
        self.hist.setdefault(k, deque(maxlen=self.WINDOW)).append(
            (max(0.0, float(handoff_ms)) * per, max(0.0, float(host_idle_ms) + float(peer_idle_ms)) * per))
        if k > self.chosen:
            self.since_probe = 0  # the probe ran (or a forced K): the next one after another PROBE_EVERY rounds
        else:
            self.since_probe += 1

    def gain(self, k: int) -> Optional[Tuple[float, float]]:
        """(extra handoff ms, saved idle ms) per 1000 tokens of K + 1 against K; None = not both measured enough."""
        a, b = self.hist.get(k), self.hist.get(k + 1)
        if not a or not b or len(a) < self.MIN_SAMPLES or len(b) < self.MIN_SAMPLES:
            return None
        ha, ia = sum(x[0] for x in a) / len(a), sum(x[1] for x in a) / len(a)
        hb, ib = sum(x[0] for x in b) / len(b), sum(x[1] for x in b) / len(b)
        return hb - ha, ia - ib

    def choose(self, ceiling: int) -> int:
        ceiling = int(ceiling)
        k = 2
        while k < ceiling:
            g = self.gain(k)
            if g is None or not (g[0] < g[1]):
                break
            k += 1
        if k == ceiling and k < self.chosen:      # a narrow pass ends the climb early: nothing was learned (the line below came with every change of width)
            self.last_kind = "auto2" if k == 2 else "adapt"
            return k
        if k != self.chosen:
            g = self.gain(min(k, self.chosen))
            self.changes += 1
            logger.info("%s RANGES K %d -> %d (measured per 1000 tokens: extra handoff %s vs saved host+peer idle %s; the rule: "
                        "K + 1 only while the extra hand-off costs less than the idle it saves; FLLIPER_FORMHP_PF_RANGES_ADAPT=0 "
                        "= the old auto rule)", MARK, self.chosen, k, "-" if g is None else f"{g[0]:.1f} ms",
                        "-" if g is None else f"{g[1]:.1f} ms")
            self.chosen = k
        pe = self.probe_every()
        if pe > 0 and k < ceiling and self.since_probe >= pe:
            self.last_kind = "probe"
            return k + 1
        self.last_kind = "auto2" if k == 2 else "adapt"
        return k


_RANGE_POLICY = RangePolicy()


def range_policy() -> RangePolicy:
    return _RANGE_POLICY


def reset_range_policy(probe_every: Optional[int] = None) -> RangePolicy:
    """A fresh policy (tests; nothing in the server resets it -- it learns over the boot)."""
    global _RANGE_POLICY
    _RANGE_POLICY = RangePolicy(probe_every)
    return _RANGE_POLICY


def _adapt_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_RANGES_ADAPT.get())
    except Exception:  # noqa: BLE001
        return True


def ranges_set() -> int:
    """The number of ranges somebody set (``FLLIPER_FORMHP_PF_OVERLAP_RANGES``, also in the running server); 0 = the rule decides."""
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_PF_OVERLAP_RANGES.get()))
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the rule
        return 0


def range_chunks(n_chunks: int, depth: int, forced: int = 0, rows: int = 0, sub_rows: int = 0) -> List[int]:
    """formhp-pfpipe-1027: sub-chunks per range for a window of ``n_chunks`` sub-chunks; [] = the window cannot be split.

    ``FLLIPER_FORMHP_PF_OVERLAP_RANGES`` > 0: that many ranges (a hard setting). 0 = the rule (formhp-pfhost-1028 F2,
    :class:`RangePolicy`): 2 ranges; 3 or 4 only while this boot's FORMHP-PFOVERLAP rounds show the extra hand-off costs less
    than the host + peer idle it saves (never more than the old auto rule: 3 from 4 sub-chunks, 4 from 8). With
    ``FLLIPER_FORMHP_PF_RANGES_ADAPT=0`` the old auto rule itself. Never more ranges than sub-chunks. Two ranges keep range A's
    rule (:func:`a_chunks`); K >= 3 split the sub-chunks evenly, the remainder to the LAST ranges (the window owner first) --
    the first ranges small, so the 3080s start early (formhp-pfbal measures and moves the sizes per card later)."""
    want, n = ranges_set(), int(n_chunks)
    if int(forced) >= 2:  # formhp-layerpf2-1031: the pass is a decided virtual window priced for exactly this K (formhp_layerpf.force)
        want = int(forced)
    elif want <= 0:
        want = _RANGE_POLICY.choose(min(_auto_ceiling(n), max(n, 2))) if _adapt_on() else _auto_ceiling(n)
    if int(rows) > 0:
        from flliper.srt import formhp_piece as _piece

        if _piece.over(rows):  # qwen-1224 (FORMHP-PIECE): a pass above the scheduler's size gets as many ranges as keep each at the old length -- what a range works in stays what its price says
            want = max(want, _piece.ranges(rows, depth))
    K = min(int(want), n)
    if K < 2:
        return []
    if K == 2:
        a = a_chunks(n, depth, rows, sub_rows)
        return [a, n - a] if a >= 1 else []
    base, rem = divmod(n, K)
    sizes = [base] * K
    for i in range(rem):
        sizes[K - 1 - i] += 1
    return sizes


def min_range_rows(sub_rows: int) -> int:
    """formhp-pfsmall-1028: the fewest rows a wavefront range may hold (``FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS``; -1, the
    default = half an exchange sub-chunk, v100-1224; ``sub_rows`` = a whole one, the rule until then; 0 = any size). A pass a few
    rows narrower than two sub-chunks is what an even split of a prompt makes: 4 095 rows one part behind the other took the 422B
    3 817 ms, 4 096 in two parts 2 656 (24.12.2026); from 768 rows on a second part costs nothing (formb137-139)."""
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        v = -1
    return max(1, int(sub_rows) // 2) if v < 0 else v


def _smallest_range(T: int, cuts: Sequence[int]) -> int:
    b = [0] + [int(c) for c in cuts] + [int(T)]
    return min(y - x for x, y in zip(b[:-1], b[1:]))


def range_cuts(T: int, sub_rows: int, depth: int, min_rows: int = 0) -> List[int]:
    """The interior row cuts of a chunk of ``T`` rows (whole sub-chunks of ``sub_rows``; [] = no split).

    formhp-pfsmall-1028 ``min_rows`` (> 0): every range holds at least that many rows. K >= 3 ranges with a smaller one fall back
    to the two-range cut (range A's rule); two ranges with a smaller one = [] -- the chunk runs sequentially. Measured
    (formb137-139): the hand-off of a wavefront round (350-435 ms at 2-4k rows) costs more than a range below ~one sub-chunk
    overlaps (B < 256 rows +620 ms a round, 256-767 +310 ms, >= 768 +-0 against sequential)."""
    n = -(-int(T) // int(sub_rows))
    try:
        from flliper.srt.formhp_layerpf import forced_k_for

        forced = forced_k_for(int(T))
    except Exception:  # noqa: BLE001 -- no planner: the range rule
        forced = 0
    sizes = range_chunks(n, depth, forced, int(T), int(sub_rows))
    cuts, acc = [], 0
    for c in sizes[:-1]:
        acc += c
        cuts.append(acc * int(sub_rows))
    cuts = [c for c in cuts if 0 < c < int(T)] if len(sizes) >= 2 else []
    if int(min_rows) > 0 and cuts and _smallest_range(T, cuts) < int(min_rows):
        if len(cuts) > 1:
            a = a_chunks(n, depth, int(T), int(sub_rows)) * int(sub_rows)
            cuts = [a] if 0 < a < int(T) else []
        if cuts and _smallest_range(T, cuts) < int(min_rows):
            return []
    return cuts

# ---------------------------------------------------------------------------------------------------------------------
# named fallbacks
# ---------------------------------------------------------------------------------------------------------------------
_FALLBACKS: Counter = Counter()
_FB_LOCK = threading.Lock()
#: formb59: a chunk from this many rows on that runs sequentially carries its reason in its FORMHP-PFOVERLAP round line (the FALLBACK
#: warning itself is sampled: the 7424-token chunks of formb59 printed ``mode=sequential`` with no visible reason)
NAME_MIN_ROWS = 4096
_PENDING_REASON: Optional[str] = None


#: (397) reasons that speak about ONE pass -- its width, its mix of requests, the PF2b stage it is -- another pass may well be cut. Every
#: other reason says the wavefront cannot cut passes of this KIND (a field of the forward batch it cannot slice, a pipeline-parallel model,
#: capture, no child backend ...): it stands until a wavefront really ran (``note_wave_ok``).
SOFT_REASONS = ("routed_window", "below_min_rows", "split_rows", "decode_window", "one_sub_chunk", "small_range", "pf2b_stage")
_WAVE: Dict[str, Any] = {"ok": 0, "hard": None, "hard_n": 0, "last": None, "kind": False}


#: 422b-1228: of these the ones that speak about the pass's width alone
WIDTH_REASONS = ("routed_window", "one_sub_chunk", "small_range", "split_rows")


def is_soft_reason(reason: Any) -> bool:
    r = str(reason)
    return r in SOFT_REASONS or r.startswith(("multi", "mode:"))


def note_wave_ok(own: bool = False) -> None:
    """(397) a pass ran as a wavefront: whatever refused the passes before it does not stand any more. ``own`` (ds41-1228): its ranges ran the model's own attention (:func:`own_attention`)."""
    with _FB_LOCK:
        _WAVE["ok"] = int(_WAVE["ok"]) + 1
        _WAVE["hard"], _WAVE["own"] = None, bool(own)


def note_own_attention() -> None:
    """The model says so when it stands (:func:`own_attention`), before its first pass."""
    with _FB_LOCK:
        _WAVE["own"] = True


def own_attention() -> bool:
    """A pass in ranges takes no attention backend of ours a range: the model has its own (DeepSeek-V4.1), and nobody need build one for a further range. It cuts its passes by what the host's runtime says of their
    width alone, not by the fields of a batch."""
    with _FB_LOCK:
        return bool(_WAVE.get("own", False))


def kind_ok() -> bool:
    """422b-1228: a pass of this process was not cut for its width alone, and nothing its batch carries speaks against a cut (:func:`note_short`): a wider one of its kind can be."""
    with _FB_LOCK:
        return bool(_WAVE.get("kind", False))


def last_reason() -> Optional[str]:
    """(397) the LAST named fallback reason (``fallback_counts`` is the boot's tally: its largest entry is the most FREQUENT reason -- device
    Z1E31 30.11. the FORMHP-LAYERPF line read "wavefront refused (pipeline_parallel)", the 256 stage passes of a PF2b episode four
    minutes earlier, while every wide pass of that request ran ``reason=field:mamba_track_mask_cpu``)."""
    with _FB_LOCK:
        return _WAVE["last"]


def window_refusal() -> Optional[str]:
    """(397) the reason of a refusal that says the wavefront cannot cut passes of this kind, standing since the last wavefront that ran
    (None = none). A planner that widens a pass FOR the wavefront asks this first: a refusal at run time cannot be undone."""
    with _FB_LOCK:
        return _WAVE["hard"]


def wave_ok_count() -> int:
    with _FB_LOCK:
        return int(_WAVE["ok"])


def wave_reset() -> None:
    with _FB_LOCK:
        _WAVE.update(ok=0, hard=None, hard_n=0, last=None, own=False, kind=False)


def fallback(reason: str, detail: str = "") -> None:
    """A chunk runs sequentially: named once per reason, then every :data:`FALLBACK_LOG_EVERY`-th time with the count; the reason
    also goes into the chunk's own ``FORMHP-PFOVERLAP ... mode=sequential reason=...`` round line (every round)."""
    global _PENDING_REASON
    with _FB_LOCK:
        _FALLBACKS[reason] += 1
        n = _FALLBACKS[reason]
        _PENDING_REASON = reason
        _WAVE["last"] = str(reason)                      # (397)
        if not is_soft_reason(reason):
            _WAVE["hard"] = str(reason)
            _WAVE["hard_n"] = int(_WAVE["hard_n"]) + 1
    if n == 1 or n % FALLBACK_LOG_EVERY == 0:
        logger.warning("%s FALLBACK reason=%s count=%d%s (this prefill chunk runs its layers sequentially: exact, no overlap)",
                       MARK, reason, n, f" detail={detail}" if detail else "")


#: v100-1224: the prompts whose too narrow pass was named (the last 64), and how many there were
_SHORT: Dict[str, Any] = {"rids": deque(maxlen=64), "prompts": 0}


def note_short(reason: str, T: int, rt: Any, batch: Any) -> None:
    """v100-1224: a pass that has two sub-chunks and still runs one part behind the other, for the rows its second part is short of, is named once a prompt. The 422B's run nacht40 (24.12.2026): 68 passes of
    4 095 rows took 3.8 s each, 2.7 at 4 096 (nacht36); every round line said ``reason=small_range``, five runs were looked through for another cause."""
    if str(reason) in WIDTH_REASONS and not kind_ok() and batch_refusal(batch) is None:
        with _FB_LOCK:
            _WAVE["kind"] = True
    if str(reason) != "small_range":
        return
    try:
        sub = int(rt.exchange.geometry.prefill_sub_chunk_rows)
        second, least, rid = int(T) - int(rt.a_rows(T)), min_range_rows(sub), str((getattr(batch, "rids", None) or ["-"])[0])
        with _FB_LOCK:
            if rid in _SHORT["rids"]:
                return
            _SHORT["rids"].append(rid)
            _SHORT["prompts"] = int(_SHORT["prompts"]) + 1
        logger.warning("%s ONE PART BEHIND THE OTHER: a pass of %d rows leaves its second part %d, %d are asked for -- %d rows short, and no card works while another does "
                       "(FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS; said once a prompt, prompts so far %d, rid=%s)", MARK, int(T), second, least, least - second, _SHORT["prompts"], rid[:64])
    except Exception:  # noqa: BLE001 -- a line, never the pass
        logger.debug("%s: a short part could not be named", MARK, exc_info=True)


_FEWER_RANGES: Counter = Counter()


def note_fewer_ranges(k: int, why: Optional[str]) -> None:
    """formhp-pfpipe-1027: a chunk wanted ``k`` ranges but runs the two-range wavefront (``why``); named once per reason, then
    sampled like a fallback (it is not a sequential round)."""
    with _FB_LOCK:
        key = f"k{int(k)}:{why}"
        _FEWER_RANGES[key] += 1
        n = _FEWER_RANGES[key]
    if n == 1 or n % FALLBACK_LOG_EVERY == 0:
        logger.warning("%s RANGES k=%d -> 2 reason=%s count=%d (this prefill chunk runs as two ranges)", MARK, int(k), why, n)


_MULTI_FRONT = [0]


def note_multi_front(k: int, base: int, ranges: int) -> None:
    """formhp-pfgap-1110: a multi-request chunk whose FIRST request is too short for a cut ran as a ``ranges``-range wavefront with
    its request ``k`` (``base`` rows of requests before it) moved to the front (formerly ``reason=multi_first_short``, sequential).
    Counted per chunk; the line is the feature's own evidence (the first 8, then every 16th); the chunk's round line reads
    ``mode=wavefront``."""
    with _FB_LOCK:
        _MULTI_FRONT[0] += 1
        n = _MULTI_FRONT[0]
    if n <= 8 or n % 16 == 0:
        logger.info("%s MULTI-FRONT request %d moved to the front (%d rows of shorter requests behind it), ranges=%d "
                    "(its first request was too short for a cut; was multi_first_short) count=%d", MARK, int(k), int(base),
                    int(ranges), n)


def multi_front_count() -> int:
    with _FB_LOCK:
        return int(_MULTI_FRONT[0])


def take_pending_reason() -> Optional[str]:
    """The reason of the last sequential decision not yet printed in a round line (consumed)."""
    global _PENDING_REASON
    with _FB_LOCK:
        r, _PENDING_REASON = _PENDING_REASON, None
    return r


def fallback_counts() -> Dict[str, int]:
    with _FB_LOCK:
        return dict(_FALLBACKS)


# ---------------------------------------------------------------------------------------------------------------------
# the wavefront: two layer loops as strictly alternating threads
# ---------------------------------------------------------------------------------------------------------------------
def _baton(r: int) -> None:
    """formhp-outtrace-1101: range ``r`` got the baton -- stamped for FORMHP-PFPOOL OUTTRACE while a pool pass is traced (a dict
    lookup otherwise)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        if _pp._OT["on"]:
            _pp.note_baton(r)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: formhp-pfovlmem-1102 MEMTRACE: lines the first wavefront windows of a process may write (then every 64th switch); FLLIPER_FORMHP_PF_MEMTRACE=0 = none
MEMTRACE_MAX_LINES = 48
_MEMTRACE_SAID = [0]


def memtrace_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF_MEMTRACE", "") or "").strip().lower() not in ("0", "false", "off", "no")


def _mem_probe() -> Optional[Tuple[int, int]]:
    """``(allocated, reserved)`` bytes of the calling thread's CUDA device (counters only: no sync, no peak reset -- CHUNK-FIT's watch owns the peaks), or None."""
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return int(torch.cuda.memory_allocated()), int(torch.cuda.memory_reserved())
    except Exception:  # noqa: BLE001 -- an instrument never breaks the baton
        pass
    return None


class WavefrontAborted(RuntimeError):
    """The other child of the wavefront raised; this one stops at its next switch (the original exception is re-raised by
    :meth:`Wavefront.run`)."""


_TLS = threading.local()


def greenlet_baton() -> bool:
    """formhp-greenwf-1101: the wavefront's ranges run as greenlets on the calling thread (``FLLIPER_FORMHP_PF_GREENLET``, default
    on, and the ``greenlet`` module importable); False = the persistent child threads."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PF_GREENLET.get()):
            return False
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        pass
    try:
        import greenlet  # noqa: F401
    except Exception:  # noqa: BLE001 -- not installed: the threads
        return False
    return True


def current() -> Optional[Tuple["Wavefront", int]]:
    """``(wavefront, child)`` when the calling thread is a wavefront child (0 = range A, 1 = range B), else None."""
    wf = getattr(_TLS, "wf", None)
    if wf is None:
        return None
    return wf, int(_TLS.child)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-cublaswf-1028: persistent wavefront children whose cuBLAS handle exists before READY, booked in the post-pool reserve
# ---------------------------------------------------------------------------------------------------------------------
# Death formb137 (boot_..._3ffeda2f21_1028_084016.D.log, 3 s after READY): "CUBLAS_STATUS_ALLOC_FAILED when calling
# cublasCreate(handle)" in unquant.py F.linear (in_proj_ba, the first cuBLAS call of the chunk) on a wavefront CHILD thread
# (_child_main), right after FORMHP-CHUNK-FIT priced the chunk against "free 587 + cache 1702" MiB. Mechanism (torch 885cf52,
# aten/src/ATen/cuda/CublasHandlePool.cpp + detail/DeviceThreadHandles.h; cuBLAS docs, cublasSetWorkspace):
#   * the cuBLAS handle is per THREAD (a thread_local PoolWindow reserves one from the pool, cublasCreate when the pool is empty;
#     released back only when the thread ends);
#   * cublasCreate allocates cuBLAS's default workspace pool with cudaMalloc -- 32 MiB on sm90+ (the 5090), 4 MiB otherwise --
#     i.e. RAW driver memory: the 1.7 GiB in torch's allocator cache cannot pay it, the chunk fit counted that cache as room;
#   * torch then gives each (handle, stream) its own workspace from the caching allocator (getChosenWorkspaceSize: 32 MiB on
#     sm 9/10/12; cuBLASLt shares it unless TORCH_CUBLASLT_UNIFIED_WORKSPACE=0).
# Run() spawned K fresh threads per chunk, so the first wavefront chunk after READY was the first cuBLAS user on K new threads
# and paid K x (32 raw + 32 cached) MiB inside the prefill, booked nowhere. The fix: K persistent children (:class:`ChildPool`),
# each makes its handle + workspace with a tiny matmul at construction (before READY, on the forward stream), and the plan books
# exactly that (:func:`cublas_booking_mib`, an item of ``formhp_plan.host_post_pool_items_mib``). A child that cannot be warmed is
# a named sequential chunk (``reason=cublas_prewarm:<error>``), never a dead rank.
#
# formhp-vramdiff-1028: range 0 runs on the CALLING thread, the pool holds K - 1 children. formb145 (bd5bc7a8a) against the LANG
# best formb129 (b23e310d5): the post-pool item 4 x (56 + 32) = 352 MiB took FORMHP-POOL-BUDGET 28385 -> 28033 MiB, the boot KV
# stage 95424 -> 68736 tokens, and every later grow paid those tokens from host expert rows -- 144 rows (3 ladder levels, ~380
# MiB) fewer at the SAME stage (host_slots 5396 vs 5252 at 131072, 2468 vs 2324 at 524288). The calling thread only waited in
# run() while its own cuBLAS handle + workspace for that very stream sat idle -- the ranges run strictly one at a time on ONE
# stream (the baton), so range 0 on the caller is the sequential path's thread, handle and workspace: one child (measured 75.9
# MiB on formb145: ws 113.5 + drv 190.0 over 4) and its 88 MiB booking come back, the wavefront keeps every range (K up to 4).

#: Raw driver bytes cublasCreate takes per handle (cuBLAS's default workspace pool + its own state, cudaMalloc'ed outside torch).
#: sm90+: MEASURED 52.5 MiB per child on the 5090 (formb139 construction: "cublas prewarm threads=4 ws_mib=105.4 drv_mib=210.0",
#: the docs' 32 MiB pool is not all of it) + a 3.5 MiB head = 56 MiB -- a FLOOR: the construction's own measurement raises the
#: item (:func:`note_measured_child_mib`), never lowers it. Older cards: the docs' 4 MiB pool (unmeasured; no child runs there).
CUBLAS_HANDLE_DRV_BYTES_SM90 = 56 * 1024 * 1024
CUBLAS_HANDLE_DRV_BYTES_OTHER = 4 * 1024 * 1024
#: formhp-cublaswf-1028b: MiB ONE child really cost at the construction (ws + drv of the prewarm / children warmed), or None
_MEASURED_CHILD_MIB: Optional[float] = None
#: the top of the range rule's ceiling (:func:`_auto_ceiling`): with FLLIPER_FORMHP_PF_OVERLAP_RANGES=0 no chunk runs more ranges
AUTO_RANGES_MAX = 4
_MIB = float(1 << 20)


def max_children(k: Optional[int] = None) -> int:
    """formhp-vramdiff-1028: child THREADS a chunk of ``k`` ranges (default :func:`max_ranges`) needs -- range 0 runs on the
    calling thread, so ``k - 1``; 0 without a split."""
    k = max_ranges() if k is None else int(k)
    return k - 1 if k >= 2 else 0


def max_ranges() -> int:
    """The most ranges a chunk can run as (range 0 on the calling thread, :func:`max_children` = the rest on child threads): ``FLLIPER_FORMHP_PF_OVERLAP_RANGES`` when > 0, else the auto ceiling
    (4). 0 or 1 = no wavefront child at all."""
    want = 0
    try:
        from flliper.srt.environ import envs

        want = int(envs.FLLIPER_FORMHP_PF_OVERLAP_RANGES.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): auto
        want = 0
    k = want if want > 0 else AUTO_RANGES_MAX
    return k if k >= 2 else 0


def _cuda_live() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001
        return False


def _sm_major() -> Optional[int]:
    if not _cuda_live():
        return None
    try:
        return int(torch.cuda.get_device_properties(torch.cuda.current_device()).major)
    except Exception:  # noqa: BLE001
        return None


def _parse_ws_config(val: Optional[str]) -> Optional[int]:
    """Bytes of ``CUBLAS_WORKSPACE_CONFIG`` (``:SIZE_KIB:COUNT`` repeated, torch's own parse), None when unset / unparsable."""
    if not val:
        return None
    import re

    pairs = re.findall(r":([0-9]+):([0-9]+)", val)
    if not pairs:
        return None
    return sum(int(s) * 1024 * int(c) for s, c in pairs)


def _lt_unified() -> bool:
    v = os.environ.get("TORCH_CUBLASLT_UNIFIED_WORKSPACE")
    return v is None or v.strip().lower() not in ("0", "false", "off", "no")


def cublas_ws_bytes() -> int:
    """Bytes torch allocates (caching allocator) per (child thread, stream): the cuBLAS workspace, plus the cuBLASLt one when the
    two are not unified. Read from torch when CUDA is up on this rank, else from the environment / torch's default for the host
    card (32 MiB: sm 9/10/12 -- the Form B host is the 5090)."""
    ws = lt = None
    if _cuda_live():
        try:
            ws = int(torch._C._cuda_getCublasWorkspaceSize())
            lt = int(torch._C._cuda_getCublasLtWorkspaceSize())
        except Exception:  # noqa: BLE001 -- an older torch without the getters: the environment
            ws = lt = None
    if ws is None:
        ws = _parse_ws_config(os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        if ws is None:
            major = _sm_major()
            ws = 4096 * 8 * 1024 if (major is None or major in (9, 10, 12)) else 4096 * 1024 * 2 + 16 * 1024 * 8
    if lt is None:
        try:
            lt = int(os.environ.get("CUBLASLT_WORKSPACE_SIZE", "1024")) * 1024
        except ValueError:
            lt = 1024 * 1024
    return int(ws) + (0 if _lt_unified() else int(lt))


def cublas_default_pool_bytes() -> int:
    """Raw driver bytes cublasCreate takes per handle: the measured floor :data:`CUBLAS_HANDLE_DRV_BYTES_SM90` on sm90+ (56 MiB),
    4 MiB before."""
    major = _sm_major()
    return CUBLAS_HANDLE_DRV_BYTES_SM90 if (major is None or major >= 9) else CUBLAS_HANDLE_DRV_BYTES_OTHER


def note_measured_child_mib(mib: Optional[float]) -> None:
    """The construction's measurement of ONE child (ws + drv); None forgets it (tests)."""
    global _MEASURED_CHILD_MIB
    _MEASURED_CHILD_MIB = None if mib is None else float(mib)


def cublas_booking_mib(k: Optional[int] = None, *, measured: bool = True) -> int:
    """MiB the host plan books for the wavefront children's cuBLAS state for chunks of up to ``k`` ranges (default
    :func:`max_ranges`): :func:`max_children` (``k - 1``: range 0 runs on the calling thread, whose handle + workspace for the
    stream already exist) threads x the larger of the floor (cublasCreate's raw bytes :func:`cublas_default_pool_bytes` + torch's
    workspace for ONE stream) and -- with ``measured`` -- what one child really cost at this process's construction. Floor on the
    5090: 3 x (56 + 32) = 264 MiB (formhp-vramdiff-1028; 352 with one child per range). The pool budget is priced BEFORE the
    construction, so it books the floor; readers after it (reports, a re-priced pool) get the measurement when it is higher. 0
    when the wavefront is off or cannot split, and with the greenlet baton (formhp-greenwf-1101: every range runs on the calling
    thread, whose handle + workspace for the stream already exist)."""
    if not enabled() or greenlet_baton():
        return 0
    return cublas_children_mib(max_children(k), measured=measured)


def cublas_children_mib(n: int, *, measured: bool = True) -> int:
    """MiB of ``n`` child threads' cuBLAS state (see :func:`cublas_booking_mib`)."""
    n = int(n)
    if n < 1:
        return 0
    per = (cublas_default_pool_bytes() + cublas_ws_bytes()) / _MIB
    if measured and _MEASURED_CHILD_MIB is not None:
        per = max(per, _MEASURED_CHILD_MIB)
    return int(math.ceil(n * per))


def _stream_key(stream: Any) -> Any:
    """The stream's CUDA handle (0 = the legacy default stream: a valid key -- current_stream() is a NEW Python object each call,
    so an ``id()`` key would re-warm every chunk); ``id()`` only for an object without one (tests)."""
    if stream is None:
        return None
    cs = getattr(stream, "cuda_stream", None)
    return int(cs) if cs is not None else id(stream)


def _prewarm_thread(device: Optional[int], stream: Any) -> Dict[str, float]:
    """On the CALLING thread: create its cuBLAS handle (+ torch's workspace for ``stream``) and run one tiny GEMM through cuBLAS and
    one through cuBLASLt (F.linear with a bias: the gemm_and_bias epilogue), so neither is first used inside a prefill. Returns
    what it cost: ``ws_mib`` (torch's caching allocator) and ``drv_mib`` (the driver beyond the allocator's reserve: cublasCreate's
    own pool). No CUDA: nothing to do."""
    if device is None or not _cuda_live():
        return {"ws_mib": 0.0, "drv_mib": 0.0, "ms": 0.0}
    t0 = time.monotonic()
    torch.cuda.set_device(device)
    with contextlib.ExitStack() as stack:
        if stream is not None:
            stack.enter_context(torch.cuda.stream(stream))
        cur = torch.cuda.current_stream()
        cur.synchronize()
        free0 = torch.cuda.mem_get_info(device)[0]
        a0, r0 = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
        torch._C._cuda_getCurrentBlasHandle()  # the handle of this thread (cublasCreate) + workspace (handle, stream)
        x = torch.ones((16, 16), dtype=torch.bfloat16, device=f"cuda:{device}")
        bias = torch.zeros(16, dtype=torch.bfloat16, device=x.device)
        y = torch.nn.functional.linear(x, x, bias)  # cuBLASLt (addmm with a 1-D bias)
        z = torch.mm(x, x)  # cuBLAS
        cur.synchronize()
        del x, bias, y, z
        a1, r1 = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
        free1 = torch.cuda.mem_get_info(device)[0]
    return {"ws_mib": max(0, a1 - a0) / _MIB, "drv_mib": max(0, (free0 - free1) - (r1 - r0)) / _MIB,
            "ms": (time.monotonic() - t0) * 1e3}


class _Done(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.exc: Optional[BaseException] = None
        self.result: Any = None


class _ChildWorker:
    """One persistent child thread: runs the jobs handed to it, in order. Its cuBLAS handle lives as long as it does."""

    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.busy = False
        self.warm: set = set()  # stream keys this thread made its handle + workspace for
        self._q: "queue.SimpleQueue" = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._loop, name=f"formhp-pfovl-w{idx}", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            fn, done = job
            try:
                done.result = fn()
            except BaseException as exc:  # noqa: BLE001 -- handed to the caller; the thread (and its handle) lives on
                done.exc = exc
            finally:
                self.busy = False
                # formhp-holder2-1029: the job's references die HERE -- before the caller wakes -- not when the next job
                # arrives. The loop-local ``fn`` is ``partial(Wavefront._child_main, i, run, ctx)``: it holds the wavefront
                # (``_res`` = every range's final hc stream) and the range closure (``ranges`` = views of the chunk's
                # embedding output, ``aux`` = every DFLASH capture of every range). Kept until the next wavefront chunk, it
                # held the last long prefill's tensors through the whole decode (formb188 FORMHP-OWED-ALLOC after
                # the give-back: dflash_completed_layer_capture 10 blocks 200.9 MiB = 5 layers x 2 ranges (20.0 / 20.2),
                # hc_combine 2 blocks 80.0 + 80.7 MiB, embedding 40.2 MiB, all born in the finished forward 0.4-2.0 s
                # before; torch allocated +1047 MiB over the boot with 29-64-row requests only,
                # slots/layer 147 of 156 with the card at the physical floor) -- the class of htsglang a7e8380de (the PP
                # loop's ``result``).
                d = done
                job = fn = done = None  # noqa: F841
                d.set()

    def call(self, fn: Callable[[], Any]) -> _Done:
        done = _Done()
        self.busy = True
        self._q.put((fn, done))
        return done

    def stop(self) -> None:
        self._q.put(None)


class ChildPool:
    """The wavefront's child threads, kept for the process (formhp-cublaswf-1028). :meth:`workers` hands out the first K; a worker
    still busy (a run that never returned) is replaced, never queued behind -- the baton protocol needs all K bodies running.
    :meth:`warm` makes each child's cuBLAS handle + workspace for a stream, ON that child, and names what it cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._workers: List[_ChildWorker] = []
        self._n = 0
        self.warm_calls = 0  # prewarms run (one per child thread and stream)
        self.started = 0  # child threads ever started

    def _new(self) -> _ChildWorker:
        w = _ChildWorker(self._n)
        self._n += 1
        self.started += 1
        return w

    def workers(self, k: int) -> List[_ChildWorker]:
        with self._lock:
            while len(self._workers) < k:
                self._workers.append(self._new())
            for i in range(k):
                if self._workers[i].busy:
                    logger.warning("%s child %d still busy from an earlier run: replaced by a new thread (unwarmed)",
                                   MARK, self._workers[i].idx)
                    self._workers[i].stop()
                    self._workers[i] = self._new()
            return list(self._workers[:k])

    def warm(self, k: int, device: Optional[int], stream: Any, *, site: str) -> Optional[str]:
        """Make the first ``k`` CHILDREN's cuBLAS state for ``stream`` (each on its own thread; a chunk of K ranges needs K - 1 of
        them, :func:`max_children`); None, or the refusal reason when a child could not (``cublas_prewarm:<error>``: the chunk then
        runs its layers sequentially). One FORMHP-PFOVERLAP line when anything was made."""
        if k < 1:
            return None
        key = _stream_key(stream)
        ws = self.workers(k)
        todo = [w for w in ws if key not in w.warm]
        if not todo:
            return None
        dones = [(w, w.call(lambda: _prewarm_thread(device, stream))) for w in todo]
        tot_ws = tot_drv = ms = 0.0
        err: Optional[BaseException] = None
        for w, d in dones:
            d.wait()
            self.warm_calls += 1
            if d.exc is not None:
                err = err or d.exc
                continue
            w.warm.add(key)
            r = d.result or {}
            tot_ws += float(r.get("ws_mib", 0.0))
            tot_drv += float(r.get("drv_mib", 0.0))
            ms = max(ms, float(r.get("ms", 0.0)))
        # what the pool budget booked (priced before the construction: the floor), the measurement compared against it
        booked = cublas_children_mib(k, measured=False)
        new_ok = len(todo) - sum(1 for _w, d in dones if d.exc is not None)
        if site == "construct" and new_ok > 0 and key is not None:
            note_measured_child_mib((tot_ws + tot_drv) / new_ok)
        warm_now = sum(1 for w in ws if key in w.warm)
        failed = sum(1 for _w, d in dones if d.exc is not None)
        line = (f"{MARK} cublas prewarm threads={warm_now} new={len(todo) - failed} "
                f"ws_mib={tot_ws:.1f} drv_mib={tot_drv:.1f} booked_mib={booked} site={site} "
                f"stream=0x{(key or 0):x} ms={ms:.1f} (the children's cuBLAS handle + workspace, made here and not inside a "
                f"prefill; booked in the host's post-pool reserve)")
        if err is not None:
            logger.warning("%s cublas prewarm FAILED on %d of %d children (%s: %s): those chunks run their layers sequentially "
                           "until a later prewarm succeeds | %s", MARK, failed, len(todo), type(err).__name__, str(err)[:200], line)
            return f"cublas_prewarm:{type(err).__name__}"
        if site != "construct" or (tot_ws + tot_drv) > booked + 1.0:
            # late: a child or a stream the construction did not warm (named: its bytes came out of a live prefill's room)
            logger.warning("%s%s", line, f" OVER the booking by {tot_ws + tot_drv - booked:.1f} MiB"
                           if (tot_ws + tot_drv) > booked + 1.0 else " LATE")
        else:
            logger.info("%s", line)
        return None


_CHILD_POOL = ChildPool()


def child_pool() -> ChildPool:
    return _CHILD_POOL


def prepare_children(k: int) -> Optional[str]:
    """Before a wavefront chunk of ``k`` RANGES (host, caller thread): its ``k - 1`` children (range 0 runs on this thread) hold
    their cuBLAS state for the CURRENT stream -- normally a set lookup (warmed at construction); a child or stream that is not is
    warmed now, named ``site=late``. Returns a fallback reason or None. The greenlet baton has no children (None)."""
    if not _cuda_live() or greenlet_baton():
        return None
    try:
        dev, stream = torch.cuda.current_device(), torch.cuda.current_stream()
    except Exception:  # noqa: BLE001
        return None
    return _CHILD_POOL.warm(max_children(int(k)), dev, stream, site="late")


def prewarm_at_construction(model_runner: Any) -> Optional[str]:
    """At Form B construction on the host (formhp_construct, before READY): :func:`max_children` children make their cuBLAS handle
    + workspace on the stream the prefill will run on (the runner's forward stream under the overlap schedule, else the current
    one). Its bytes are the plan's ``prefill wavefront cuBLAS`` post-pool item. The greenlet baton warms nothing (no child thread)."""
    if not enabled() or not _cuda_live() or greenlet_baton():
        return None
    k = max_children()
    if k < 1:
        return None
    sa = getattr(model_runner, "server_args", None)
    overlap = sa is not None and not bool(getattr(sa, "disable_overlap_schedule", False))
    stream = getattr(model_runner, "forward_stream", None) if overlap else None
    if stream is None:
        stream = torch.cuda.current_stream()
    return _CHILD_POOL.warm(k, torch.cuda.current_device(), stream, site="construct")


class Wavefront:
    """Run K range bodies (``fn_0 .. fn_{K-1}``, K >= 2) as cooperating threads: exactly one runs at any time, range 0 first; a
    child gives the baton away only by :meth:`switch_to` (or :meth:`yield_next` / :meth:`hand_to` / :meth:`switch`) or by
    returning. The caller's torch state that is per THREAD (current CUDA device + stream, grad / inference mode) and its context
    variables (the forward context with the attention backend) are carried into each child; each child gets its OWN copy of
    the context, so ``forward_context(...)`` inside one child is invisible to the others.

    formhp-pfpipe-1027 (K ranges, the baton ring of vLLM's micro-batching ``make_ubatch_contexts``, Apache-2.0, cut to the
    window protocol): ranges 0 .. K-2 are EARLY ranges -- each runs its dense of layer l, puts its MoE sub-chunks and yields to the
    next range (:meth:`yield_next`); range K-1 OWNS the window of layer l and, as each early range's last chunk comes back, hands
    it its rows (:meth:`hand_to`): that range runs its dense of layer l + 1 and opens / extends window l + 1, then yields back to
    the owner. ``m`` is the cut of two ranges (an int: A | B, the formhp-pfovl-1026 driver) or the sequence of interior cuts."""

    def __init__(self, T: int, m: Any, *, deadline_s: float = SWITCH_DEADLINE_S):
        self.T = int(T)
        cuts = [int(m)] if not isinstance(m, (list, tuple)) else [int(c) for c in m]
        self.bounds = [0] + cuts + [self.T]
        if any(b <= a for a, b in zip(self.bounds[:-1], self.bounds[1:])):
            raise ValueError(f"{MARK}: the range cuts {cuts} of {self.T} rows are not strictly increasing inside (0, T)")
        self.K = len(self.bounds) - 1
        self.m = self.bounds[1]
        self.pending: Dict[int, "SplitWindow"] = {}
        self.deadline_s = float(deadline_s)
        self.switches = 0
        #: formhp-pfgil-1028: when the baton was last given (monotonic ns); the woken range adds the delay until it runs
        #: (the Condition's wake-up + the GIL) to formhp_gilclock's ``baton`` (FORMHP-PFPY baton_ms)
        self._t_hand = 0
        self._cv = threading.Condition()
        self._turn: Optional[int] = None
        self._alive = [False] * self.K
        self._abort = False
        self._exc: List[Optional[BaseException]] = [None] * self.K
        self._res: List[Any] = [None] * self.K
        #: the window owner that handed a range its rows and takes the baton back when that range yields or ends
        self.resume: Optional[int] = None
        self._state = self._capture_torch_state()
        #: formhp-greenwf-1101: the ranges are greenlets on the calling thread (the dispatcher = :meth:`run`'s greenlet)
        self._green = greenlet_baton()
        self._disp: Any = None
        self._gs: List[Any] = []
        #: formhp-pfovlmem-1102: allocated bytes at the run's start / the highest sample / the last sample (the per-switch deltas)
        self._mem0: Optional[int] = None
        self._mem_hi = 0
        self._mem_last = 0

    def rows(self, i: int) -> Tuple[int, int]:
        """``(start, n)`` of range ``i``."""
        return self.bounds[i], self.bounds[i + 1] - self.bounds[i]

    @staticmethod
    def _capture_torch_state() -> Dict[str, Any]:
        st: Dict[str, Any] = {"grad": torch.is_grad_enabled(), "inference": torch.is_inference_mode_enabled(),
                              "device": None, "stream": None}
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                st["device"] = torch.cuda.current_device()
                st["stream"] = torch.cuda.current_stream()
        except Exception:  # noqa: BLE001 -- no CUDA state to carry
            pass
        return st

    def _enter_torch_state(self, stack: contextlib.ExitStack) -> None:
        st = self._state
        if st["device"] is not None:
            torch.cuda.set_device(st["device"])
        if st["stream"] is not None:
            stack.enter_context(torch.cuda.stream(st["stream"]))
        if st["inference"]:
            stack.enter_context(torch.inference_mode(True))
        else:
            stack.enter_context(torch.set_grad_enabled(st["grad"]))

    def _next_alive(self, i: int) -> Optional[int]:
        for d in range(1, self.K + 1):
            j = (i + d) % self.K
            if self._alive[j]:
                return j
        return None

    def _child_main(self, i: int, fn: Callable[[], Any], ctx: contextvars.Context) -> None:
        _TLS.wf, _TLS.child = self, i
        try:
            with self._cv:
                while self._turn != i and not self._abort:
                    self._cv.wait(1.0)
                if self._abort:
                    return
                self._baton_taken()
            with contextlib.ExitStack() as stack:
                self._enter_torch_state(stack)
                self._res[i] = ctx.run(fn)
        except BaseException as exc:  # noqa: BLE001 -- handed to run(), which re-raises it on the caller
            self._exc[i] = exc
            with self._cv:
                if not isinstance(exc, WavefrontAborted):
                    self._abort = True
        finally:
            _TLS.wf = None
            with self._cv:
                self._alive[i] = False
                r = self.resume
                self._turn = r if (r is not None and self._alive[r]) else self._next_alive(i)
                if self._turn is not None:
                    _baton(self._turn)
                self._t_hand = time.monotonic_ns()
                self._cv.notify_all()

    def _baton_taken(self) -> None:
        """Under ``self._cv``: this range runs now -- the hand-over's delay to formhp_gilclock (formhp-pfgil-1028)."""
        t = self._t_hand
        if t:
            self._t_hand = 0
            try:
                from flliper.srt import formhp_gilclock

                formhp_gilclock.baton(time.monotonic_ns() - t)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the baton
                pass

    def _mem_start(self) -> None:
        pr = _mem_probe() if memtrace_on() else None
        if pr is not None:
            self._mem0 = self._mem_hi = self._mem_last = int(pr[0])

    def _mem_note(self, i: int, j: int) -> None:
        """formhp-pfovlmem-1102 (FAB0, the 12288-row / 3-range window priced 2913 MiB, peak 7786: the design promises the largest range's
        transient, the measurement is 0.62-1.09 MiB per TOTAL row): at every baton hand-over the allocated / reserved bytes, the change since the
        last hand-over and the running high -- which range held what when the card filled. The first MEMTRACE_MAX_LINES switches of the process, then
        every 64th. Counters only."""
        if self._mem0 is None:
            return
        n = self.switches
        if _MEMTRACE_SAID[0] >= MEMTRACE_MAX_LINES and n % 64:
            return
        pr = _mem_probe()
        if pr is None:
            return
        alloc, res = int(pr[0]), int(pr[1])
        d = alloc - self._mem_last
        self._mem_last = alloc
        self._mem_hi = max(self._mem_hi, alloc)
        _MEMTRACE_SAID[0] += 1
        try:
            rows_i, rows_j = self.rows(i)[1], self.rows(j)[1]
        except Exception:  # noqa: BLE001
            rows_i = rows_j = -1
        logger.info("%s-MEM switch=%d range %d(%d rows) -> %d(%d rows) allocated_mib=%d reserved_mib=%d d_alloc_mib=%+d high_mib=%d over_start_mib=%d",
                    MARK, n, i, rows_i, j, rows_j, alloc >> 20, res >> 20, d >> 20, self._mem_hi >> 20, (self._mem_hi - int(self._mem0)) >> 20)

    def _mem_end(self) -> None:
        if self._mem0 is None:
            return
        over = max(0, int(self._mem_hi) - int(self._mem0))
        logger.info("%s-MEM RUN ranges=%d rows=%d switches=%d start_mib=%d high_mib=%d over_start_mib=%d per_total_row_mib=%.3f per_largest_range_row_mib=%.3f "
                    "(the allocated high seen AT hand-overs; the design says the second figure is the constant, the first is what the price "
                    "assumed away)", MARK, self.K, self.T, self.switches, int(self._mem0) >> 20, int(self._mem_hi) >> 20, over >> 20,
                    over / float(1 << 20) / max(1, self.T),
                    over / float(1 << 20) / max(1, max(self.bounds[k + 1] - self.bounds[k] for k in range(self.K))))

    def _me(self) -> int:
        cur = current()
        if cur is None or cur[0] is not self:
            raise RuntimeError(f"{MARK}: switch() called outside this wavefront's children")
        return cur[1]

    def switch_to(self, j: int) -> None:
        """Give the baton to child ``j`` (if it still runs) and wait until it comes back."""
        i = self._me()
        if self._green:
            self._g_switch_to(i, j)
            return
        with self._cv:
            if self._abort:
                raise WavefrontAborted(f"{MARK}: another range raised")
            if j == i or not self._alive[j]:
                return
            self._turn = j
            _baton(j)  # formhp-outtrace-1101
            self.switches += 1
            self._mem_note(i, j)  # formhp-pfovlmem-1102
            self._t_hand = time.monotonic_ns()
            self._cv.notify_all()
            t0 = time.monotonic()
            while self._turn != i and not self._abort:
                self._cv.wait(1.0)
                if time.monotonic() - t0 > self.deadline_s:
                    self._abort = True
                    self._cv.notify_all()
                    raise WavefrontAborted(f"{MARK}: range {i} waited {self.deadline_s:.0f} s for the baton")
            if self._abort:
                raise WavefrontAborted(f"{MARK}: another range raised")
            self._baton_taken()

    def yield_next(self) -> None:
        """An early range after opening / extending its window: back to the owner that handed it its rows, else (the round's
        first window) on to the next range, which runs its dense of the same layer."""
        i = self._me()
        r = self.resume
        self.switch_to(r if (r is not None and r != i) else min(i + 1, self.K - 1))

    def hand_to(self, r: int) -> None:
        """The window owner hands range ``r`` its rows: ``r`` runs (its dense of the next layer, its window opening) and yields
        back here."""
        i = self._me()
        prev, self.resume = self.resume, i
        try:
            self.switch_to(r)
        finally:
            self.resume = prev

    def switch(self) -> None:
        """Two ranges: give the baton to the other child (if it still runs) and wait until it comes back. K > 2: :meth:`yield_next`."""
        i = self._me()
        if self.K == 2:
            self.switch_to(1 - i)
        else:
            self.yield_next()

    def run(self, *fns: Callable[[], Any]) -> Tuple[Any, ...]:
        """All children to the end; returns their results in range order; the first real exception of a child is re-raised."""
        self._mem_start()  # formhp-pfovlmem-1102
        try:
            return self._run_ranges(*fns)
        finally:
            self._mem_end()

    def _run_ranges(self, *fns: Callable[[], Any]) -> Tuple[Any, ...]:
        if len(fns) != self.K:
            raise ValueError(f"{MARK}: {len(fns)} range bodies for {self.K} ranges")
        if self._green:
            return self._g_run(fns)
        # formhp-cublaswf-1028: bodies 1 .. K-1 run on the PERSISTENT children of the pool (their cuBLAS handle + workspace made
        # at construction), not on threads spawned per chunk -- a fresh thread is a fresh cublasCreate inside the prefill.
        # formhp-vramdiff-1028: body 0 runs HERE, on the calling thread (which only waited before): its handle + workspace for
        # this stream already exist (the sequential path's), so the pool -- and the post-pool booking -- is K - 1 children.
        workers = _CHILD_POOL.workers(self.K - 1)
        self._alive = [True] * self.K
        with self._cv:
            self._turn = 0  # before any child starts: range 0 (this thread) runs first, the children wait for their turn
            _baton(0)  # formhp-outtrace-1101
        dones = [w.call(functools.partial(self._child_main, i, fn, contextvars.copy_context()))
                 for i, (w, fn) in enumerate(zip(workers, fns[1:]), start=1)]
        prev = (getattr(_TLS, "wf", None), getattr(_TLS, "child", None))
        try:
            self._child_main(0, fns[0], contextvars.copy_context())
        finally:
            _TLS.wf, _TLS.child = prev  # the caller's own state (None outside a wavefront), not the child's reset
        with self._cv:
            while any(self._alive):
                self._cv.wait(1.0)
        for d in dones:
            d.wait()
        return self._results()

    def _results(self) -> Tuple[Any, ...]:
        real = [e for e in self._exc if e is not None and not isinstance(e, WavefrontAborted)]
        if real:
            raise real[0]
        if any(e is not None for e in self._exc):
            raise next(e for e in self._exc if e is not None)
        return tuple(self._res)

    # ---- formhp-greenwf-1101: the same baton protocol with greenlets on the calling thread ------------------------------------
    # One OS thread: torch's per-thread state (device, stream, grad / inference mode) and the cuBLAS handle + workspace are the
    # caller's for every range, so nothing is entered per range; each range greenlet runs in its OWN copy of the caller's
    # contextvars (``gr_context``), so ``forward_context(...)`` inside one range stays invisible to the others, as with the threads.
    # Every hand-over goes through the dispatcher (:meth:`_g_run`): a range sets the next turn and switches to it; a range that
    # ends returns to it. A range that raises aborts the others at their switch point (WavefrontAborted thrown into them).
    def _g_main(self, i: int, fn: Callable[[], Any]) -> None:
        try:
            self._res[i] = fn()
        except BaseException as exc:  # noqa: BLE001 -- handed to run(), which re-raises it on the caller
            self._exc[i] = exc
            if not isinstance(exc, WavefrontAborted):
                self._abort = True
        finally:
            self._alive[i] = False
            r = self.resume
            self._turn = r if (r is not None and self._alive[r]) else self._next_alive(i)
            self._t_hand = time.monotonic_ns()

    def _g_switch_to(self, i: int, j: int) -> None:
        if self._abort:
            raise WavefrontAborted(f"{MARK}: another range raised")
        if j == i or not self._alive[j]:
            return
        self._turn = j
        self.switches += 1
        self._mem_note(i, j)  # formhp-pfovlmem-1102
        self._t_hand = time.monotonic_ns()
        self._disp.switch()  # back here when the dispatcher gives this range the baton again (or throws the abort)
        if self._abort:
            raise WavefrontAborted(f"{MARK}: another range raised")

    def _g_run(self, fns: Sequence[Callable[[], Any]]) -> Tuple[Any, ...]:
        import greenlet as _gl

        self._alive = [True] * self.K
        self._disp = _gl.getcurrent()
        self._gs = []
        for i, fn in enumerate(fns):
            g = _gl.greenlet(functools.partial(self._g_main, i, fn), parent=self._disp)
            g.gr_context = contextvars.copy_context()
            self._gs.append(g)
        self._turn = 0
        prev = (getattr(_TLS, "wf", None), getattr(_TLS, "child", None))
        try:
            while any(self._alive):
                if self._abort:
                    for k, g in enumerate(self._gs):
                        if not self._alive[k]:
                            continue
                        if not g:  # never started: nothing to unwind
                            self._alive[k] = False
                            continue
                        _TLS.wf, _TLS.child = self, k
                        g.throw(WavefrontAborted(f"{MARK}: another range raised"))
                        self._alive[k] = False
                    break
                j = self._turn
                if j is None or not self._alive[j]:
                    j = next(k for k in range(self.K) if self._alive[k])
                    self._turn = j
                _TLS.wf, _TLS.child = self, j
                _baton(j)  # formhp-outtrace-1101
                self._baton_taken()
                self._gs[j].switch()
        finally:
            _TLS.wf, _TLS.child = prev
            self._gs = []
            self._disp = None
        return self._results()


# ---------------------------------------------------------------------------------------------------------------------
# one split MoE window (state shared by the K children through the host runtime)
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class RangePart:
    """One early range's rows of a split window: ``[start, start + n)``, its sub-chunks ``[k0, k1)``, its wire tensors (the
    early puts read them), its output once handed."""

    r: int
    start: int
    n: int
    k0: int
    k1: int
    h: torch.Tensor
    ids: torch.Tensor
    w: torch.Tensor
    shared: Optional[torch.Tensor]
    h_wire: Optional[torch.Tensor] = None
    ids32: Optional[torch.Tensor] = None
    w32: Optional[torch.Tensor] = None
    rows_ready: bool = False
    #: formhp-routerids-1109: the event recorded on the PRODUCING stream right after h_wire / ids32 / w32 were made (``_pfo_add_part``, the range's
    #: compute stream); the put streams wait on THIS event before the part's first early put. Recording it at the first put instead took whatever
    #: stream was current there -- inside a credit spin's idle flush that is a put stream, and the 3080s got the chunk before the router had
    #: written it (230v7w2: 20480 router ids outside 0..511 = one 2048-row chunk x top-k 10, on both 3080s)
    ready_ev: Optional[Any] = None
    #: qwen-uebertrag-1223 (q9): ``{peer: (ids32, w32)}`` of the range's rows for the seats the prefill relief takes experts from (their relieved lookups masked)
    wire: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    out: Optional[torch.Tensor] = None
    handed: bool = False
    #: formhp-pendfree-1104: the early-put copy's stream-ordered release (formhp_pendfree.Ticket; None = record_stream / nothing put)
    pendfree: Optional[Any] = None
    #: ds41-1228 (FORMHP-PFHYB-RANGES): the CPU's part of this range's rows (formhp_pfhyb.PendingCpuPart), begun behind the range's own router; None = the window has one for all its rows
    light: Optional[Any] = None


@dataclasses.dataclass
class SplitWindow:
    """Window ``layer`` of a wavefront round: the early ranges' parts (range 0 opened it, ranges 1 .. K-2 extended it; their
    sub-chunks put early when ``early``), the chunks already put (in order), each part's output once collected (its hand-off).
    ``m`` / ``k_a`` = rows / sub-chunks of the early parts so far (two ranges: range A's)."""

    wf: Any
    layer: int
    round_no: int
    seq: int
    T: int
    m: int
    k_a: int
    plan: Any
    parts: List[RangePart] = dataclasses.field(default_factory=list)
    early: bool = False
    join_reason: str = ""
    round_started: bool = False
    assigned: bool = False
    host_rows: Optional[List[int]] = None
    placed: int = 0
    k_pre: int = 0
    t_open: float = 0.0
    t_put_end: float = 0.0
    t_first_collect: float = 0.0
    #: qwen-uebertrag-1223 (q9): the relieved window (formhp_pf_relief.ReliefWindow) range A opened before its first early put; None = not relieved
    rlf: Optional[Any] = None
    #: ds41-1228 (FORMHP-PFHYB-RANGES): what the CPU's jobs of the ranges computed, for the one note a window
    light_sum: List[Any] = dataclasses.field(default_factory=list)

    def bounds(self) -> List[Tuple[int, int]]:
        return list(self.plan)

    @property
    def handed(self) -> bool:
        return all(p.handed for p in self.parts)

    def part_of_chunk(self, k: int) -> Optional[RangePart]:
        for p in self.parts:
            if p.k0 <= k < p.k1:
                return p
        return None

    def next_unhanded(self) -> Optional[RangePart]:
        for p in self.parts:
            if not p.handed:
                return p
        return None


# ---------------------------------------------------------------------------------------------------------------------
# the instrument
# ---------------------------------------------------------------------------------------------------------------------
class OverlapClock:
    """One ``FORMHP-PFOVERLAP`` line per prefill round on the host (wavefront AND sequential rounds, so both can be compared):

    * ``overlap_ms``   host-thread ms spent on the OTHER range's dense/attention while this range's requests were at the
                       3080s (dense(B,l) after A's put + dense(A,l+1) inside the hand-off); 0 in a sequential round;
    * ``host_idle_ms`` host-thread ms spinning on the 3080s' partials (the exchange's arrival waits of the round's windows);
    * ``peer_idle_ms`` host view of the 3080s' idle time: per window the gap from the previous window's last collected
                       partial to this window's first request put (no request outstanding at the peers); their own clock is
                       ``FORMHP-PREFILLCLOCK rank=1/2 wait_ms``;
    * ``h2d_ms`` / ``h2d_hidden_ms`` / ``h2d_exposed_ms``  the host card's cold-expert copy time and the part of it the
                       compute stream stalled on (``cold_wait``, the exposed part) -- hidden = h2d - exposed;
    * ``split`` / ``joined``  windows with A put early / handed after the whole window, ``join=reason:count``;
    * ``ranges`` / ``range_rows``  (formhp-pfpipe-1027) the token ranges of the round's wavefront and their rows (a_rows = the
                       first range, b_rows = the rest);
    * ``xwin_puts``    (formhp-pfpipe-1027) early range chunks put while the previous window's chunk on their slot was not yet
                       collected (every 3080 had read it); ``idle_puts`` of those (or any early chunk) put from the window owner's
                       spins; ``open_ms`` the host ms of opening the windows (stamp + early puts) -- inside the hand-off, so
                       handoff_ms - open_ms is the next range's dense on the host thread."""

    def __init__(self, rank: int, emit: Optional[Callable[[str], None]] = None):
        self.rank = int(rank)
        self.emit = emit if emit is not None else (lambda s: logger.info(s))
        self.n = 0
        self.lines: List[str] = []
        #: qwen-uebertrag-1223: the passes so far, on every line -- the last line of a run says how many overlapped and why the others did not
        self.overlapped = 0
        self.wide = [0, 0]                 # passes of NAME_MIN_ROWS rows or more: overlapped, sequential
        self.sequential: Counter = Counter()
        self._reset()

    def _count(self) -> str:
        """This pass into the totals. -> ``passes=<overlapped>/<sequential> wide=<overlapped>/<sequential> by=<reason:count,...>``."""
        wave = self.mode == "wavefront"
        if wave:
            self.overlapped += 1
        else:
            self.sequential[self.reason] += 1
        if self.tokens >= NAME_MIN_ROWS:
            self.wide[0 if wave else 1] += 1
        by = ",".join(f"{k}:{v}" for k, v in self.sequential.most_common()) or "-"
        return f"passes={self.overlapped}/{sum(self.sequential.values())} wide={self.wide[0]}/{self.wide[1]} by={by}"

    def _reset(self) -> None:
        self.active = False
        self.round_no = -1
        self.mode = "sequential"
        self.tokens = 0
        self.m = 0
        self.t0 = 0.0
        self.overlap_ms = 0.0
        self.handoff_ms = 0.0
        self.host_idle_ms = 0.0
        self.peer_idle_ms = 0.0
        self.split = 0
        self.joined = 0
        self.join: Counter = Counter()
        self.deferred_puts = 0
        self.xwin_puts = 0
        self.idle_puts = 0
        self.open_ms = 0.0
        self.ranges: List[int] = []
        self.told = 0                      # qwen-1226: the number of ranges somebody had set when the pass was cut
        self.reason = "-"
        self.relief = "relief=-"           # qwen-uebertrag-1223 (q9): how many of the pass's windows were relieved, and why the others were not
        self._last_collect_end: Optional[float] = None
        self.cold: Dict[str, float] = {}

    def begin(self, round_no: int, tokens: int, *, mode: str, m: int = 0, t0: Optional[float] = None) -> None:
        self._reset()
        self.active = True
        self.round_no, self.tokens, self.mode, self.m = int(round_no), int(tokens), mode, int(m)
        self.told = ranges_set()
        self.t0 = time.perf_counter() if t0 is None else float(t0)

    def first_put(self, t: float) -> None:
        if self.active and self._last_collect_end is not None:
            self.peer_idle_ms += max(0.0, (t - self._last_collect_end) * 1000.0)

    def window_done(self, t_last_collect_end: float, xchg_wait_ms: float) -> None:
        if self.active:
            self._last_collect_end = t_last_collect_end
            self.host_idle_ms += max(0.0, float(xchg_wait_ms))

    def note_split(self, sp: SplitWindow) -> None:
        if not self.active:
            return
        if sp.early and not sp.join_reason:
            self.split += 1
            if sp.t_first_collect > 0.0 and sp.t_put_end > 0.0:
                self.overlap_ms += max(0.0, (sp.t_first_collect - sp.t_put_end) * 1000.0)
        else:
            self.joined += 1
            self.join[sp.join_reason or "unknown"] += 1

    def note_handoff(self, ms: float) -> None:
        if self.active:
            self.handoff_ms += max(0.0, ms)

    def note_cold(self, times: Optional[Dict[str, float]]) -> None:
        if self.active and times:
            self.cold = dict(times)

    def end(self, windows: int, ended: Optional[float] = None) -> Optional[str]:
        if not self.active:
            return None
        wall = ((time.perf_counter() if ended is None else ended) - self.t0) * 1000.0
        h2d = float(self.cold.get("cold_h2d", 0.0))
        exposed = min(h2d, float(self.cold.get("cold_wait", 0.0)))
        self.n += 1
        join = ",".join(f"{k}:{v}" for k, v in sorted(self.join.items())) or "-"
        line = (f"{MARK} rank={self.rank} round={self.round_no} mode={self.mode} tokens={self.tokens} a_rows={self.m} "
                f"b_rows={self.tokens - self.m if self.m else 0} windows={windows} split={self.split} joined={self.joined} "
                f"wall_ms={wall:.1f} overlap_ms={self.overlap_ms + self.handoff_ms:.1f} handoff_ms={self.handoff_ms:.1f} "
                f"host_idle_ms={self.host_idle_ms:.1f} peer_idle_ms={self.peer_idle_ms:.1f} h2d_ms={h2d:.1f} "
                f"h2d_hidden_ms={h2d - exposed:.1f} h2d_exposed_ms={exposed:.1f} deferred_puts={self.deferred_puts} "
                f"xwin_puts={self.xwin_puts} idle_puts={self.idle_puts} open_ms={self.open_ms:.1f} "
                f"ranges={len(self.ranges) if self.ranges else (2 if self.m else 1)} "
                f"range_rows={'/'.join(str(r) for r in self.ranges) if self.ranges else '-'} "
                f"ranges_rule={'-' if not self.ranges else 'set' if self.told else _RANGE_POLICY.last_kind} "
                f"join={join} reason={self.reason} {self.relief} n={self.n} {self._count()} (overlap = host ms on the other range's dense while this range's requests were at the "
                f"3080s; host_idle = host spins on the 3080s' partials; peer_idle = host view of the gaps with no request at the "
                f"3080s, their own clock is FORMHP-PREFILLCLOCK rank=1/2 wait_ms; h2d_exposed = the host card's compute stalled on "
                f"a cold copy, hidden = h2d - exposed; passes / wide = overlapped/sequential so far, wide = of {NAME_MIN_ROWS} rows or more, by = why the "
                f"sequential ones)")
        self.lines.append(line)
        if self.mode == "wavefront" and self.ranges:
            try:  # formhp-pfhost-1028 F2: the round's figures move the range rule (host-local, outside the hot path)
                from flliper.srt import formhp_piece as _piece

                if not _piece.over(self.tokens) and not self.told and not ranges_set():  # (told: a pass that was still on its way when the number was taken back) qwen-1224: a pass above the scheduler's size has its ranges given (:func:`range_chunks`), it says nothing about the old ones
                    _RANGE_POLICY.observe(len(self.ranges), self.tokens, self.handoff_ms, self.host_idle_ms, self.peer_idle_ms)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                pass
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            pass
        self.active = False
        return line


def overlap_clock_from_env(rank: int) -> Optional[OverlapClock]:
    """On with the prefill clock (``FLLIPER_FORMHP_PREFILLCLOCK``, default on)."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PREFILLCLOCK.get()):
            return None
    except Exception:  # noqa: BLE001
        pass
    return OverlapClock(rank)


# ---------------------------------------------------------------------------------------------------------------------
# forward batch: the two ranges as two consecutive chunked-prefill chunks
# ---------------------------------------------------------------------------------------------------------------------
class ForwardBatchSplitRefused(Exception):
    """The batch cannot be cut into two chunks by this module (the reason is the message: a fallback reason; ``detail`` the
    numbers behind it, printed in the FALLBACK line)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        return self.reason


#: token-indexed tensors: sliced [a:b]
_TOKEN_FIELDS = ("input_ids", "positions", "out_cache_loc")
#: token-indexed on the LAST axis: sliced [..., a:b] (formb59: the VL model sets the M-RoPE positions [3, T] on every text chunk too)
_TOKEN_LAST_AXIS = ("mrope_positions",)
#: rewritten for the child (lengths, sums, metadata flags)
_REWRITTEN = ("seq_lens", "seq_lens_cpu", "seq_lens_sum", "orig_seq_lens", "extend_num_tokens", "extend_seq_lens",
              "extend_seq_lens_cpu", "extend_prefix_lens", "extend_prefix_lens_cpu", "extend_start_loc",
              "extend_logprob_start_lens_cpu", "num_token_non_padded", "num_token_non_padded_cpu", "mamba_track_indices",
              "mamba_track_mask", "mamba_track_seqlens", "mamba_track_mask_cpu", "mamba_track_seqlens_cpu",
              "pdflip_turn_tracks",   # nemochonk-1222: the range that holds the turn's anchor writes it (:func:`turn_refusal` where it cannot)
              "forward_metadata_ready", "forward_metadata_planned_bs",
              "forward_metadata_planned_num_tokens", "forward_metadata_replan_equivalent")
#: formhp-pfpipe-1027 (formb112: 14 of 58 chunks >= 8k ran sequentially with reason=field:mm_input_embeds, 230 instead of 173
#: ms per 1k tokens): fields the VL embedding routine fills BEFORE the language model (general_mm_embed_routine: the merged
#: embeddings ARE the forward's hidden states, which the wavefront slices per range) and only the PARENT batch's readers use
#: after the layer loop (the logits processor, the MTP draft). The children carry None: a layer that read one would fail loudly,
#: never read the whole chunk's rows as its range's.
_PARENT_ONLY = ("mm_input_embeds",)
#: per-request / per-forward values the model layers read unchanged (one request: the same for both chunks)
_COPIED = ("forward_mode", "batch_size", "req_pool_indices", "req_pool_indices_cpu", "return_logprob", "is_prefill_only", "kv_session_spill_tick",
           "kv_session_prefill_spill", "spec_algorithm", "is_extend_in_batch", "all_extend_in_batch", "can_run_dp_cuda_graph",
           "can_run_dp_breakable_cuda_graph", "global_forward_mode", "sampling_info", "rids", "capture_hidden_mode",
           "return_hidden_states_before_norm", "reuse_dsa_topk_indices", "split_index", "dp_padding_mode", "padded_static_len",
           "next_token_logits_buffer", "temperature", "top_p", "rids_int", "bootstrap_room_ids_int", "return_pooled_hidden_states",
           "mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices",
           # formhp-stagepersist-1103: per request the END length of its prompt (the persistent KV staging buffer's capacity source). Missing here, batch_refusal /
           # multi_refusal refused EVERY Form B extend with ``field:kvs_end_lens`` and the wavefront was off (review of package 1, B1)
           "kvs_end_lens",
           # formhp-wf1b5-1114: the ScheduleBatch's request objects BY REFERENCE (ForwardBatch.reqs, formhp-pf2b-s3-1112 F1: the seam an aborted PF2b stage pass reaches
           # its in-flight requests through). init_new sets it on EVERY extend, so ``field:reqs`` would refuse every chunk once ``mamba_track_mask_cpu`` is known. Per request
           # (A = r0 alone gets ``reqs[:1]``), read by no layer; the parent keeps the full list.
           "reqs")
#: nemochonk-1222 (v100 fields). Device, candidate 1832d5e34e, 22.12.: "FORMHP-PFOVERLAP FALLBACK reason=field:mamba_track_mask_cpu" --
#: all 80 acceptance rounds of >= 1728 tokens ran sequentially, because the 14.11. fix (28809df21f, desk/formhp-wf1b5-1114) never reached
#: this line.
#: The fields below are REFUSED BY NAME when a chunk sets them (``field:<name>``): that chunk runs its layers sequentially and stays exact. Each entry
#: names the path that sets the field. A Form B host's text EXTEND sets none of them: ForwardBatch.init_new builds that batch from the scheduler's
#: prepare_for_extend, and test_v100_wavefront_fields_1222 runs the real init_new.
#: Every ForwardBatch field is in exactly ONE class (:func:`field_class`). A field in no class is UNKNOWN: it is also refused by name, named on the
#: FIELDS line, and the test fails on it.
_REFUSED: Dict[str, str] = {
    "out_cache_loc_dsv4": "DeepSeek V4's compressed K/V locations (the dsv4 pools)",
    "input_embeds": "a request that brings its own embeddings instead of token ids",
    "replace_embeds": "embedding replacement of a request (replace_embeds / replace_positions)",
    "replace_positions": "embedding replacement of a request (replace_embeds / replace_positions)",
    "token_type_ids": "token types of a cross-encoder / BERT request (non-generation)",
    "encoder_lens": "encoder-decoder models", "encoder_out_cache_loc": "encoder-decoder models",
    "encoder_cached": "encoder-decoder models", "encoder_lens_cpu": "encoder-decoder models",
    "dimensions": "a Matryoshka embedding request (prefill-only)",
    "multi_item_delimiter_indices": "multi-item scoring (prefill-only, --enable-mis)",
    # the logprob family comes with return_logprob: named first (reason=logprob), let through together with it under FLLIPER_FORMHP_PF_OVERLAP_LOGPROB (:data:`_LOGPROB`)
    "top_logprobs_nums": "the logprob family (with return_logprob)", "token_ids_logprobs": "the logprob family (with return_logprob)",
    "extend_input_logprob_token_ids_gpu": "the logprob family (with return_logprob)",
    "mm_inputs": "a multimodal request's items (the vision routine's per-request inputs; a text request's list is all None = empty)",
    "spec_info": "a speculative input (draft / verify / flip bootstrap); a pure EXTEND of the target carries none (the worker sets it for the NEXT round)",
    "draft_penalties": "what the MTP head's drafts of a decode round are taken off (FORMHP-PENALTY); a prompt pass drafts nothing",
    "lora_ids": "LoRA adapters (a text request's list is all None = empty; the LoRA batch info is the parent's)",
    "minimax_m3_precached_sparse_layers": "MiniMax M3",
    "original_global_num_tokens_cpu": "DP attention / MLP sync", "_original_batch_size": "DP attention / MLP sync (idle padding)",
    "_original_forward_mode": "DP attention / MLP sync (idle padding)", "global_num_tokens_cpu": "DP attention / MLP sync",
    "global_num_tokens_gpu": "DP attention / MLP sync", "global_num_tokens_for_logprob_cpu": "DP attention / MLP sync",
    "global_num_tokens_for_logprob_gpu": "DP attention / MLP sync", "dp_local_start_pos": "DP attention", "dp_local_num_tokens": "DP attention",
    "global_dp_buffer_len": "DP attention",
    "tbo_split_seq_index": "two-batch overlap", "tbo_parent_token_range": "two-batch overlap", "tbo_padded_len": "two-batch overlap",
    "tbo_children": "two-batch overlap",
    "hidden_states": "split prefill (pdmux) state between layer groups", "residual": "split prefill (pdmux) state between layer groups",
    "model_specific_states": "Gemma 3's per-forward state",
    "cross_attention_custom_mask": "Mllama cross attention",
    "attn_cp_metadata": "context parallel", "attn_dcp_metadata": "decode context parallel", "dcp_kv_mask": "decode context parallel",
    "ngram_embedding_info": "n-gram embedding models",
    "req_all_ids_flat": "the KV canary's token assert (debug switch)", "req_all_ids_lens": "the KV canary's token assert (debug switch)",
}
#: what a request for probabilities brings along. Only the logits processor reads it: behind the layers, from the PARENT batch, over the whole pass's rows (the ranges' outputs come back in
#: one piece, in the pass's order). The ranges carry none of it and do not ask for any (:func:`_child_copy`).
_LOGPROB = ("top_logprobs_nums", "token_ids_logprobs", "extend_input_logprob_token_ids_gpu")
#: nemochonk-1222 (v100 fields): attributes the runtime sets on a ForwardBatch OUTSIDE its dataclass fields. copy.copy carries them into every child.
#: The parent's per-forward CACHES are DROPPED in the children, because they describe the whole chunk's rows and each child computes its own.
#: One of them is dangerous: ``_qsa_lens_checked`` is cached by COUNT only, so a child would read the parent's lengths.
_DYN_DROPPED: Dict[str, str] = {
    "_formhp_kvs_meta": "formhp_kvstream.extend_meta_for: the pass's extend meta, cached under (device, lengths)",
    "_qsa_lens_checked": "qwen_sparse_attn_backend.qsa_forward_lens: the pass's checked lengths, cached by their count only",
    "_formhp_req_slots": "qwen_sparse_attn_backend._req_slots_host: the batch's request slots, read from the card once",
    "_attn_output": "radix_attention: a layer's output rows of the pass",
    "_draft_rows": "formhp_draft_tail: the rows whose features the draft wants, counted from the pass's first; formhp_draft_tail.children gives every range its own part",
}
#: ... and the attributes of other paths, refused by name (``attr:<name>``). A Form B host sets none of them.
_DYN_REFUSED: Dict[str, str] = {
    "cp_v2_input_ids": "context parallel v2 (layers/cp/base.py)",
    "hisparse_coordinator": "HiSparse (model_runner, --hisparse)",
    "decode_trtllm_mla_metadata": "TRT-LLM MLA decode",
    "mha_one_shot": "DeepSeek MHA prefill", "mha_return_lse": "DeepSeek MHA prefill", "using_mha_one_shot_fp8_dequant": "DeepSeek MHA prefill",
    "num_prefix_chunks": "DeepSeek MHA prefill (chunked prefix)",
    "npu_indexer_sin_cos_cache": "the NPU DSA indexer",
}
#: the classes in the order the FIELDS line names them; "dynamic" = an attribute outside the dataclass in none of the two tables above (carried
#: into the children as copy.copy always did, NAMED on the FIELDS line)
FIELD_CLASSES = ("token", "token_last_axis", "rewritten", "parent_only", "copied", "refused", "dropped", "dynamic", "unknown")


def field_class(name: str) -> str:
    """nemochonk-1222 (v100 fields): the cut's class of a ForwardBatch field / attribute -- token (sliced [a:b]), token_last_axis (sliced [..., a:b]),
    rewritten (lengths, sums, flags, the track tensors and their mirrors), parent_only (None in the children), copied (passed on unchanged;
    the multi cut gives A the first request's entry of the per-request ones), refused (named fallback when set), dropped (a per-forward cache:
    not in the children), unknown (in no table: refused by name when set). For an attribute outside the dataclass, "unknown" means "dynamic"."""
    if name in _TOKEN_FIELDS:
        return "token"
    if name in _TOKEN_LAST_AXIS:
        return "token_last_axis"
    if name in _REWRITTEN:
        return "rewritten"
    if name in _PARENT_ONLY:
        return "parent_only"
    if name in _COPIED:
        return "copied"
    if name in _REFUSED or name in _DYN_REFUSED:
        return "refused"
    if name in _DYN_DROPPED:
        return "dropped"
    return "unknown"


def unclassified_fields(cls: Any = None) -> List[str]:
    """nemochonk-1222 (v100 fields): the dataclass fields of ``cls`` (default: ForwardBatch) in no class of the cut -- [] is the contract."""
    if cls is None:
        from flliper.srt.model_executor.forward_batch_info import ForwardBatch as cls  # noqa: N813
    return [f.name for f in dataclasses.fields(cls) if field_class(f.name) == "unknown"]


def _child_copy(fb: Any) -> Any:
    """A shallow copy of ``fb`` for a child (or a rotated parent) without the parent's per-forward caches (:data:`_DYN_DROPPED`)."""
    c = copy.copy(fb)
    d = getattr(c, "__dict__", None)
    if d is not None:
        for name in _DYN_DROPPED:
            d.pop(name, None)
    if getattr(c, "return_logprob", False):   # (:data:`_LOGPROB`: the parent's alone)
        c.return_logprob = False
        for name in _LOGPROB:
            setattr(c, name, None)
    return c


def _is_empty(v: Any) -> bool:
    if v is None or v is False:
        return True
    if isinstance(v, (list, tuple, set, dict)) and not v:
        return True
    if isinstance(v, (list, tuple)) and all(x is None for x in v):
        return True
    return False


def _first_of(v: Any) -> Any:
    """formhp-wf1b5-1114: ``[v[0]]`` of a per-request plain-list mirror, else None (a mirror the parent does not carry stays None)."""
    if isinstance(v, (list, tuple)) and len(v) > 0:
        return [v[0]]
    return None


def _track_entry(fb: Any) -> Tuple[int, int]:
    """(track seqlen, mask bit) of the chunk's first request. From the scheduler's own lists, which the two tensors were built from (``mamba_track_mask_cpu`` / ``mamba_track_seqlens_cpu``): a read from the
    card waits for everything queued in front of it -- 95B, 24.12.2026, 200k prompt: 3.3-6.1 ms of every pause between two pieces stood here. Without the lists, or with
    ``FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS=0``, one read, as before."""
    from flliper.srt.environ import envs

    mk, sq = getattr(fb, "mamba_track_mask_cpu", None), getattr(fb, "mamba_track_seqlens_cpu", None)
    if envs.FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS.get() and isinstance(mk, (list, tuple)) and isinstance(sq, (list, tuple)) and mk and sq:
        return int(sq[0]), int(bool(mk[0]))
    seqlen, on = (int(x) for x in torch.stack([
        fb.mamba_track_seqlens.reshape(-1)[:1].to(torch.int64),
        fb.mamba_track_mask.reshape(-1)[:1].to(torch.int64),
    ]).reshape(-1).tolist())
    return seqlen, on


def _set_mirrors(c: Any, fb: Any, *, carries: bool, seqlen: Any = None, first_only: bool = False, clear_first: bool = False) -> None:
    """formhp-wf1b5-1114 (formb 1114 boots: 100 % of the chunks >= 4096 ran ``mode=sequential reason=field:mamba_track_mask_cpu``): the
    plain-list mirrors ``mamba_track_mask_cpu`` / ``mamba_track_seqlens_cpu`` (forward_batch_info.py, 11.11. PF2b track_cuts) follow the
    TENSORS they mirror in the child -- same rows, same bit, same seqlen. A child without the track carries neither (None, as the tensors);
    A of a multi-request cut carries r0's entry only (``first_only``); B of a multi-request cut keeps the parent's list with r0's bit
    off when A took the track (``clear_first``). A mirror the parent does not carry stays None."""
    mk, sq = getattr(fb, "mamba_track_mask_cpu", None), getattr(fb, "mamba_track_seqlens_cpu", None)
    if not carries:
        c.mamba_track_mask_cpu = None
        c.mamba_track_seqlens_cpu = None
        return
    if first_only:
        c.mamba_track_mask_cpu = _first_of(mk)
        c.mamba_track_seqlens_cpu = _first_of(sq)
        if seqlen is not None and c.mamba_track_seqlens_cpu is not None:
            c.mamba_track_seqlens_cpu = [int(seqlen)]
        return
    c.mamba_track_mask_cpu = list(mk) if isinstance(mk, (list, tuple)) else None
    c.mamba_track_seqlens_cpu = list(sq) if isinstance(sq, (list, tuple)) else None
    if seqlen is not None and c.mamba_track_seqlens_cpu:
        c.mamba_track_seqlens_cpu[0] = int(seqlen)
    if clear_first and c.mamba_track_mask_cpu:
        c.mamba_track_mask_cpu[0] = False


#: nemochonk-1222 (v100): can the linear backend write a turn anchor's second track from ONE range of the pass? ``backend``: it said so, ``off``: the boot's
#: self-test said no, the reason. qwen-uebertrag-1223: ``grid`` = the rows between two snapshots of the backend, ``kinds`` = the kinds of state a pass in ranges writes
#: ``live``: a function that says whether the kernels that test ran on are still the ones a pass takes (their switch can be turned in the running server), None = nobody asks
_TURN_CUT: Dict[str, Any] = {"backend": False, "off": None, "live": None}
TURN_ENV = "FLLIPER_FORMHP_PF_OVERLAP_TURN"


def note_turn_cut_backend(grid: int = 1) -> None:
    """The linear backend writes a turn's snapshot from the range that holds it. ``grid``: the snapshots lie every that many rows behind the first row of the
    backend's own pass, or behind its last row (GDN: the chunk kernel's states, ``mamba_cache_chunk_size``); 1 = behind every row (GDP). A range starts at a
    multiple of the sub-chunk, so it keeps the grid of the whole pass; one that would not is refused (:func:`_turn_violation`)."""
    _TURN_CUT["backend"] = True
    _TURN_CUT["grid"] = max(1, int(grid))


def note_turn_cut_kinds(*kinds: str) -> None:
    """qwen-uebertrag-1223: the model's side states of a turn that a pass in ranges writes like a whole one (Qwen4-Exp: ``ple_conv`` by the PLE layer of the
    range that holds the anchor, ``ple_ngram`` once behind all ranges). A kind nobody named here keeps the pass sequential."""
    _TURN_CUT["kinds"] = _turn_kinds() | {str(k) for k in kinds}


def _turn_kinds() -> set:
    return {"gdn"} | set(_TURN_CUT.get("kinds") or ())


def turn_cut_off(why: Optional[str]) -> None:
    """The boot's self-test: a snapshot written from a range is not the whole pass's -- such a pass runs its layers one after the other, as before."""
    _TURN_CUT["off"] = why


def _turn_mode() -> str:
    """``0`` = refused, ``probe`` = passes of probes only (:func:`_probes_only`), anything else = on."""
    return os.environ.get(TURN_ENV, "1").strip().lower()


def turn_cut_tested() -> bool:
    """The boot's self-test ran and held, whatever the switch says."""
    return _TURN_CUT["off"] is None


def turn_cut_while(live: Optional[Callable[[], bool]]) -> None:
    """The self-test ran on kernels a switch can leave: while ``live()`` says no, such a pass runs its layers one after the other."""
    _TURN_CUT["live"] = live


def turn_cut_on() -> bool:
    live = _TURN_CUT.get("live")
    return bool(_TURN_CUT["backend"]) and turn_cut_tested() and _turn_mode() != "0" and (live is None or bool(live()))


def _probes_only(fb: Any) -> bool:
    """EVERY request of the pass carries a probe's own salt (``formhp_pdv100_adopt.PROBE_SALT``): its nodes and anchors lie in that salt's namespace of the tree,
    no other request can resume on them, and the disk tier writes none of them (``formhp_l3d._queue_path``). A batch that does not name its requests is none."""
    from flliper.srt.formhp_pdv100_adopt import PROBE_SALT

    reqs = list(getattr(fb, "reqs", None) or ())
    salts = [getattr(r, "extra_key", None) for r in reqs]
    return bool(reqs) and len(reqs) >= int(getattr(fb, "batch_size", 1) or 1) and all(isinstance(s, str) and s.startswith(PROBE_SALT) for s in salts)


def turn_refusal(fb: Any) -> Optional[str]:
    """Why a pass that writes a turn anchor (pdflip/turn_anchor.py: a second track at the start of the prompt's last message) does not overlap, None = it may.

    Finding (22.12., c11 + c12): one pass in 12 of 74 real turns with a pass of 4096 rows or more ran sequentially for this field alone, +101 ms in the median
    (a 7863-row pass 670 ms beside the same prompt's overlapped 496 and 513). The anchor's position lies in one of the ranges; that range's backend writes it.
    FLLIPER_FORMHP_PF_OVERLAP_TURN=0 = refused as before, ``probe`` = only a pass whose requests are all probes overlaps (no real turn writes an
    anchor this way before the acceptance has read one); both also in the runtime switch file."""
    turn = getattr(fb, "pdflip_turn_tracks", None)
    if turn is None or not len(turn):
        return None
    if (turn_cut_on() and callable(getattr(turn, "cut", None)) and set(turn.need) <= _turn_kinds() and (_turn_mode() != "probe" or _probes_only(fb))):
        return None
    return "field:pdflip_turn_tracks"


def _turn_halves(fb: Any, m: int) -> Tuple[Any, Any]:
    """The turn descriptors of the two children of a cut at row ``m``. A descriptor the batch does not match writes nothing in the whole pass either
    (``turn_anchor.forward_rows`` names it): neither child gets one."""
    turn = getattr(fb, "pdflip_turn_tracks", None)
    if turn is None or not len(turn):
        return turn, turn
    if not turn.geometry_matches(int(getattr(fb, "batch_size", 1) or 1), _host_int_list(fb.extend_prefix_lens_cpu), _host_int_list(fb.extend_seq_lens_cpu)):
        return None, None
    return turn.cut(m)


def turn_whole(fb: Any) -> None:
    """The pass runs whole after all (a refusal behind the cut): what it writes counts again, not what its pieces would have."""
    turn = getattr(fb, "pdflip_turn_tracks", None)
    if turn is not None and getattr(turn, "parts", None):
        turn.parts = ()


def _turn_violation(children: Sequence[Any]) -> Optional[Tuple[str, str]]:
    """Every child's turn entries lie in the rows it runs, at a row the backend has a state for: the check before any backend reads them."""
    grid = int(_TURN_CUT.get("grid") or 1)
    for i, c in enumerate(children):
        t = getattr(c, "pdflip_turn_tracks", None)
        if t is None or not len(t):
            continue
        pre, ext = _host_int_list(c.extend_prefix_lens_cpu), _host_int_list(c.extend_seq_lens_cpu)
        if not t.geometry_matches(int(getattr(c, "batch_size", 1) or 1), pre, ext) or any(not 0 <= x - p <= e for x, p, e in zip(t.targets, t.prefixes, t.ext_lens)):
            return "turn", f"child {'AB'[i]}: targets {t.targets} prefixes {t.prefixes} rows {t.ext_lens} against {pre} / {ext}"
        if grid > 1 and any((x - p) % grid and x - p != e for x, p, e in zip(t.targets, t.prefixes, t.ext_lens)):
            return "turn_grid", f"child {'AB'[i]}: targets {t.targets} prefixes {t.prefixes} rows {t.ext_lens}: no state on the grid of {grid} rows"
    return None


def logprob_on() -> bool:
    """FLLIPER_FORMHP_PF_OVERLAP_LOGPROB (default on): a pass that is asked for probabilities is cut, too -- the pass everybody else's prompt runs, and the one the plan's post was measured with. Off, it runs in one
    piece: on the 95B it held 3 832 MiB where 3 522 are booked (in ranges 3 193), and a check with probabilities only ever looks at a pass no other prompt of that length runs. Read at every pass."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_OVERLAP_LOGPROB.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_PF_OVERLAP_LOGPROB", "") or "1").strip().lower() in ("1", "true", "on", "yes")


def batch_refusal(fb: Any) -> Optional[str]:
    """None when ``fb`` is a plain one-request EXTEND chunk this module can cut; else the fallback reason (a field name for any
    field it does not know how to cut, so a new field never gets sliced wrongly by silence)."""
    mode = getattr(fb, "forward_mode", None)
    try:
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        if mode != ForwardMode.EXTEND:
            return f"mode:{getattr(mode, 'name', mode)}"
    except Exception:  # noqa: BLE001 -- a test double without the enum: duck-typed check below
        if mode is None or not getattr(mode, "is_extend", lambda: False)():
            return "mode"
    if dataclasses.is_dataclass(fb):
        note_fields(fb)   # nemochonk-1222: the FIELDS line -- every set field of an EXTEND chunk by its class, once per new name
    if int(getattr(fb, "batch_size", 0) or 0) != 1:
        return "batch_size"
    asked = bool(getattr(fb, "return_logprob", False))
    if asked and not logprob_on():
        return "logprob"
    for name in ("mamba_cow_src_indices", "mamba_clear_indices"):
        v = getattr(fb, name, None)
        if v is not None and getattr(v, "numel", lambda: len(v))() > 0:
            return f"field:{name}"  # applied by the runner before the forward (model_runner); still set = unknown path
    why = turn_refusal(fb)
    if why is not None:
        return why
    if dataclasses.is_dataclass(fb):
        for f in dataclasses.fields(fb):
            if f.name in _PASSING or (asked and f.name in _LOGPROB):
                continue
            if _field_set(f, getattr(fb, f.name, None)):
                return f"field:{f.name}"   # refused (_REFUSED) or unknown: named
        for name in _dynamic_attrs(fb):
            if name in _DYN_REFUSED:
                return f"attr:{name}"
    return None


#: the classes whose fields the cut takes over (sliced, rewritten, parent-only, copied)
_PASSING = frozenset(_TOKEN_FIELDS) | frozenset(_TOKEN_LAST_AXIS) | frozenset(_REWRITTEN) | frozenset(_PARENT_ONLY) | frozenset(_COPIED)


def _field_set(f: Any, v: Any) -> bool:
    """True when dataclass field ``f`` holds ``v`` that is neither empty nor the field's default (what batch_refusal refuses for a refused / unknown field)."""
    if _is_empty(v):
        return False
    if f.default is not dataclasses.MISSING:
        try:
            if v == f.default:
                return False
        except Exception:  # noqa: BLE001 -- a tensor compared to a default: not the default
            pass
    return True


def _dynamic_attrs(fb: Any) -> List[str]:
    """The instance attributes of ``fb`` outside its dataclass fields (set by the runtime on the object)."""
    d = getattr(fb, "__dict__", None)
    if not d or not dataclasses.is_dataclass(fb):
        return []
    names = {f.name for f in dataclasses.fields(fb)}
    return [k for k in d if k not in names]


def fields_census(fb: Any) -> Dict[str, List[str]]:
    """nemochonk-1222 (v100 fields): {class: [names]} of every dataclass field of ``fb`` that is set (not empty, not its default) and every
    attribute outside the dataclass, by :func:`field_class` (an attribute in no table: "dynamic")."""
    out: Dict[str, List[str]] = {}
    if not dataclasses.is_dataclass(fb):
        return out
    for f in dataclasses.fields(fb):
        v = getattr(fb, f.name, None)
        if f.name == "pdflip_turn_tracks":
            try:
                on = v is not None and bool(len(v))
            except TypeError:
                on = v is not None
        else:
            on = _field_set(f, v)
        if on:
            out.setdefault(field_class(f.name), []).append(f.name)
    for name in _dynamic_attrs(fb):
        c = field_class(name)
        out.setdefault("dynamic" if c == "unknown" else c, []).append(name)
    return out


_FIELDS_SEEN: set = set()


def reset_fields_census() -> None:
    with _FB_LOCK:
        _FIELDS_SEEN.clear()


def note_fields(fb: Any) -> Optional[str]:
    """nemochonk-1222 (v100 fields; main): writes ``FORMHP-PFOVERLAP FIELDS``. The first EXTEND chunk
    the cut sees names EVERY field it sets, by class, plus the ForwardBatch fields in no class. A later chunk names only the (class, name) pairs not
    named yet. A refused, unknown or dynamic entry marks a chunk the cut refuses or carries blind, so the line names it before the next boot has to.
    Never raises."""
    try:
        census = fields_census(fb)
        pairs = {(c, n) for c, ns in census.items() for n in ns}
        with _FB_LOCK:
            new = pairs - _FIELDS_SEEN
            if not new:
                return None
            first = not _FIELDS_SEEN
            _FIELDS_SEEN.update(new)
        parts = []
        for c in FIELD_CLASSES:
            ns = sorted(n for cc, n in new if cc == c)
            if ns:
                parts.append(f"{c} [{' '.join(ns)}]")
        line = f"{MARK} FIELDS {'first' if first else 'new'}: " + " | ".join(parts)
        if first:
            un = unclassified_fields(type(fb))
            line += (f"; unclassified ForwardBatch fields: {' '.join(un) if un else 'none'} (refused / unknown = this chunk falls back by name; "
                     "dynamic = an attribute outside the dataclass the children carry unchanged)")
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a prefill
        logger.debug("%s FIELDS not written: %s", MARK, exc)
        return None


def _one(t: Any, value: int) -> Any:
    """A [1] tensor like ``t`` holding ``value`` (no host read of ``t``)."""
    if isinstance(t, torch.Tensor):
        return torch.full_like(t, int(value))
    if isinstance(t, list):
        return [int(value)]
    return t


def build_children(fb: Any, m: int, *, track_chunk: Optional[int] = None) -> Tuple[Any, Any]:
    """``(fb_a, fb_b)``: the one-request EXTEND chunk ``fb`` of ``T`` tokens (prefix ``p``) as two consecutive chunks of ``m`` and
    ``T - m`` tokens -- exactly the batches the scheduler builds at chunk size ``m``: A = prefix p, B = prefix p + m, same request
    slot, the KV locations of each range, the mamba radix track on the chunk whose range holds the tracked boundary.
    Raises :class:`ForwardBatchSplitRefused` (the message is the fallback reason)."""
    why = batch_refusal(fb)
    if why is not None:
        raise ForwardBatchSplitRefused(why)
    T = int(fb.input_ids.shape[0])
    if not (0 < m < T):
        raise ForwardBatchSplitRefused("split_rows")
    if fb.extend_prefix_lens_cpu is None or fb.extend_seq_lens_cpu is None or fb.seq_lens_cpu is None:
        raise ForwardBatchSplitRefused("cpu_lens")
    p = int(fb.extend_prefix_lens_cpu[0])
    if int(fb.extend_seq_lens_cpu[0]) != T:
        raise ForwardBatchSplitRefused("extend_len")
    if fb.positions is None or int(fb.positions.shape[-1]) != T or int(fb.out_cache_loc.shape[0]) != T:
        raise ForwardBatchSplitRefused("token_fields")
    for name in _TOKEN_LAST_AXIS:
        v = getattr(fb, name, None)
        if v is not None and int(v.shape[-1]) != T:
            raise ForwardBatchSplitRefused(f"token_fields:{name}")
    # the tracked boundary (formhp-wavefix-1026): which range holds it, and the track seqlen that range's backend needs so that ITS
    # _init_track_ssm_indices / _init_track_conv_indices copy the same state the unsplit chunk would (see track_plan)
    track_child = None
    track_seqlens = (None, None)
    parent_track = None
    if fb.mamba_track_mask is not None and fb.mamba_track_seqlens is not None:
        if track_chunk is None:
            raise ForwardBatchSplitRefused("track_chunk_size")
        seqlen, on = _track_entry(fb)
        if on:
            track_child, track_seqlens = track_plan(p, T, m, seqlen, int(track_chunk))
            parent_track = (seqlen, int(track_chunk))
        # mask off (extend shorter than the chunk grid): nothing is tracked in this chunk -- neither child carries the track
    children = []
    turns = _turn_halves(fb, m)
    for i, (a, b) in enumerate(((0, m), (m, T))):
        c = _child_copy(fb)   # nemochonk-1222: without the parent's per-forward caches
        c.pdflip_turn_tracks = turns[i]
        n = b - a
        prefix = p + a
        for name in _TOKEN_FIELDS:
            v = getattr(fb, name)
            setattr(c, name, v[..., a:b] if name == "positions" else v[a:b])
        for name in _TOKEN_LAST_AXIS:
            v = getattr(fb, name, None)
            if v is not None:
                setattr(c, name, v[..., a:b])
        for name in _PARENT_ONLY:
            if hasattr(c, name):
                setattr(c, name, None)
        c.extend_num_tokens = n
        c.extend_seq_lens = _one(fb.extend_seq_lens, n)
        c.extend_seq_lens_cpu = [n]
        c.extend_prefix_lens = _one(fb.extend_prefix_lens, prefix)
        c.extend_prefix_lens_cpu = [prefix]
        c.extend_start_loc = _one(fb.extend_start_loc, 0) if fb.extend_start_loc is not None else None
        c.seq_lens = _one(fb.seq_lens, prefix + n)
        c.seq_lens_cpu = _one(fb.seq_lens_cpu, prefix + n)
        c.seq_lens_sum = prefix + n
        if fb.orig_seq_lens is not None:
            c.orig_seq_lens = _one(fb.orig_seq_lens, prefix + n)
        if fb.extend_logprob_start_lens_cpu is not None:
            c.extend_logprob_start_lens_cpu = [n]
        if fb.num_token_non_padded is not None:
            c.num_token_non_padded = _one(fb.num_token_non_padded, n)
        if fb.num_token_non_padded_cpu is not None:
            c.num_token_non_padded_cpu = n
        if track_child is None or track_child != i:
            c.mamba_track_indices = None
            c.mamba_track_mask = None
            c.mamba_track_seqlens = None
        elif track_seqlens[i] != parent_track[0]:
            c.mamba_track_seqlens = _one(fb.mamba_track_seqlens, track_seqlens[i])
        # formhp-wf1b5-1114: the plain-list mirrors follow the tensors (None where the child carries no track)
        _set_mirrors(c, fb, carries=c.mamba_track_mask is not None,
                     seqlen=track_seqlens[i] if (track_child is not None and track_child == i) else None)
        # the runner applied clear / copy-on-write of the request's mamba slot before the forward (they are None here); A runs
        # first, B must never repeat a slot operation
        if i == 1:
            c.mamba_cow_src_indices = None
            c.mamba_cow_dst_indices = None
            c.mamba_clear_indices = None
        c.forward_metadata_ready = False
        c.forward_metadata_planned_bs = None
        c.forward_metadata_planned_num_tokens = None
        c.forward_metadata_replan_equivalent = False
        children.append(c)
    # formhp-wavefix-1026: the cheap host check of the cut BEFORE any child backend or kernel sees it -- a violated invariant is a
    # named sequential fallback (reason=meta:<invariant>), never a device-side assert in the middle of a wavefront
    bad = split_violation(fb, children[0], children[1], m, track=parent_track,
                          track_owner=track_child, track_seqlens=track_seqlens) or _turn_violation(children)
    if bad is not None:
        raise ForwardBatchSplitRefused(f"meta:{bad[0]}", bad[1])
    return children[0], children[1]



def build_children_k(fb: Any, cuts: Sequence[int], *, track_chunk: Optional[int] = None) -> List[Any]:
    """formhp-pfpipe-1027: the one-request EXTEND chunk ``fb`` as K = len(cuts) + 1 consecutive chunked-prefill chunks at the
    interior row ``cuts`` -- cut one after the other by :func:`build_children` (each cut the same invariants, the same named
    refusals; the mamba radix track lands in the range whose kernel reproduces it)."""
    out: List[Any] = []
    rest, base = fb, 0
    for c in cuts:
        a, rest = build_children(rest, int(c) - base, track_chunk=track_chunk)
        out.append(a)
        base = int(c)
    out.append(rest)
    return out

def build_children_multi_k(fb: Any, cuts: Sequence[int], *, track_chunk: Optional[int] = None) -> List[Any]:
    """formhp-latte-1029: the multi-request chunk at the interior ``cuts`` (all strictly inside its first request): the
    ranges before the last are r0's consecutive one-request chunks, the last continues r0 and carries the other requests."""
    out: List[Any] = []
    rest, base = fb, 0
    for c in cuts:
        a, rest = build_children_multi(rest, int(c) - base, track_chunk=track_chunk)
        out.append(a)
        base = int(c)
    out.append(rest)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# formhp-latte-1029 WAVEFRONT MULTI: a chunk that carries several requests (the rest of one prompt + the head of the next)
# ---------------------------------------------------------------------------------------------------------------------
#: per-request values of the parent that range A (the first request alone) carries as its first entry
_PER_REQ_A = ("req_pool_indices", "req_pool_indices_cpu", "rids", "rids_int", "bootstrap_room_ids_int", "temperature", "top_p", "orig_seq_lens", "kvs_end_lens", "reqs")


def multi_on() -> bool:
    """FLLIPER_FORMHP_PF_OVERLAP_MULTI (default on): a multi-request extend chunk is cut inside its FIRST request."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_OVERLAP_MULTI.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PF_OVERLAP_MULTI", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def multi_refusal(fb: Any) -> Optional[str]:
    """None when ``fb`` is a multi-request EXTEND chunk :func:`build_children_multi` can cut; else the fallback reason (the
    one-request refusals of :func:`batch_refusal` for every other field)."""
    bs = int(getattr(fb, "batch_size", 0) or 0)
    if bs < 2:
        return "batch_size"
    if not multi_on():
        return "batch_size"
    one = copy.copy(fb)
    one.batch_size = 1
    why = turn_refusal(fb) or batch_refusal(one)   # the turn's question counts the pass's requests: asked of the batch as it is
    if why is not None:
        return why
    ext = _host_int_list(fb.extend_seq_lens_cpu)
    pre = _host_int_list(fb.extend_prefix_lens_cpu)
    if ext is None or pre is None or len(ext) != bs or len(pre) != bs:
        return "multi_cpu_lens"
    if sum(ext) != int(fb.input_ids.shape[0]):
        return "multi_extend_len"
    return None


def multi_first_rows(fb: Any) -> int:
    """Rows of the chunk's first request (its extend length); 0 when unreadable."""
    ext = _host_int_list(getattr(fb, "extend_seq_lens_cpu", None))
    return int(ext[0]) if ext else 0


def multi_cuts(fb: Any, cuts: Sequence[int], min_rows: int = 0) -> List[int]:
    """The cuts of a multi-request chunk: only those strictly inside its first request (the ranges before the last one are
    that request's consecutive chunks; the last range continues it and carries every other request whole). [] = no cut keeps
    every range at least ``min_rows`` rows."""
    T = int(fb.input_ids.shape[0])
    t0 = multi_first_rows(fb)
    out = [int(c) for c in cuts if 0 < int(c) < t0]
    while out and int(min_rows) > 0 and _smallest_range(T, out) < int(min_rows):
        out = out[:-1] if len(out) > 1 else []
    return out


#: per-request values the rotation moves with their request (everything per-request the children read or rewrite)
_ROLL_REQ = _PER_REQ_A + ("seq_lens", "seq_lens_cpu", "extend_seq_lens", "extend_seq_lens_cpu", "extend_prefix_lens",
                          "extend_prefix_lens_cpu", "extend_logprob_start_lens_cpu", "mamba_track_indices", "mamba_track_mask",
                          "mamba_track_seqlens", "mamba_track_mask_cpu", "mamba_track_seqlens_cpu")


def multi_front(fb: Any) -> int:
    """formhp-pfgap-1110: the request a multi-request chunk is cut inside when its first request holds no cut -- the longest
    one (the first of equal lengths; 0 = the first is the longest, nothing to rotate)."""
    ext = _host_int_list(getattr(fb, "extend_seq_lens_cpu", None)) or [0]
    return max(range(len(ext)), key=lambda i: (ext[i], -i))


def _roll_req(v: Any, k: int) -> Any:
    """The per-request ``v`` as ``v[k:] + v[:k]`` (no host read of a device tensor)."""
    if isinstance(v, torch.Tensor):
        return torch.cat([v[k:], v[:k]]) if v.dim() >= 1 and int(v.shape[0]) > k else v
    if isinstance(v, (list, tuple)):
        return type(v)(list(v[k:]) + list(v[:k])) if len(v) > k else v
    return v


def _roll_rows(v: Any, base: int) -> Any:
    """The token rows of ``v`` (last axis) as ``v[..., base:]`` then ``v[..., :base]``."""
    return torch.cat([v[..., base:], v[..., :base]], dim=-1)


def rotated_range_views(x: torch.Tensor, base: int, bounds: Sequence[int], dim: int = 0) -> List[torch.Tensor]:
    """formhp-pfgap-1110, the INPUT of a rotated chunk without a copy of the chunk: range ``[a, b)`` of the rotated order (the rows
    of request k..bs-1 first, the ``base`` rows of the requests before it last) is a VIEW of ``x`` (the chunk in its own request
    order) -- ``x[base + a : base + b]``. Only the LAST range wraps (the long request's tail, then the short requests' ``base``
    rows): that one is cut from the two views, ``(b - a)`` rows. Every other range allocates nothing."""
    T = int(x.shape[dim])
    if base <= 0 or base >= T:
        return [x.narrow(dim, int(a), int(b) - int(a)) for a, b in zip(bounds[:-1], bounds[1:])]
    out: List[torch.Tensor] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        a, b = int(a), int(b)
        if b <= T - base:
            out.append(x.narrow(dim, base + a, b - a))
        elif a >= T - base:
            out.append(x.narrow(dim, a - (T - base), b - a))
        else:
            out.append(torch.cat([x.narrow(dim, base + a, T - base - a), x.narrow(dim, 0, base)], dim=dim))
    return out


def cat_unrotated(parts: Sequence[torch.Tensor], base: int) -> torch.Tensor:
    """formhp-pfgap-1110, the OUTPUT of a rotated chunk in the chunk's own request order in ONE ``torch.cat`` -- the very allocation
    the unrotated chunk's final cat makes (no second copy): the short requests' ``base`` rows are the tail of the last range's
    output, they come first; then the ranges in order, the last one without its tail."""
    if base <= 0:
        return torch.cat(list(parts), dim=0)
    last = parts[-1]
    n = int(last.shape[0])
    return torch.cat([last[n - base:]] + list(parts[:-1]) + [last[: n - base]], dim=0)


def rot_term_bytes(rows: int) -> int:
    """formhp-pfgap-1110 BOOKING of what a rotated chunk of ``rows`` rows allocates beyond the unrotated one: the last range's input
    (at most ``rows - sub`` rows of the hyper-connection stream: every cut is >= one sub-chunk) + the host index tensors of the
    rotated batch (:data:`ROT_META_BYTES_PER_ROW`). Added to the pass price (``formhp_pfpool.price_parts`` term ``rot``); 0 when the
    feature is off, the geometry is not registered, or the chunk is below the wavefront rows."""
    rb = int(_ROT["row_bytes"])
    if rb <= 0 or not multi_front_on() or int(rows) < NAME_MIN_ROWS:
        return 0
    return max(0, int(rows) - int(_ROT["sub_rows"])) * rb + ROT_META_BYTES_PER_ROW * int(rows)


def note_rot_geometry(row_bytes: int, sub_rows: int = 2048) -> None:
    """The model registers one hidden row of the stream the layer loop carries (``hc_count * hidden_size * itemsize``)."""
    _ROT["row_bytes"] = max(0, int(row_bytes))
    _ROT["sub_rows"] = max(1, int(sub_rows))


#: the host index tensors a rotation copies per row: input_ids, positions, out_cache_loc (int64) + the PLE batch's req_indices,
#: token_offsets (int64), valid_tokens (bool) = 41 B, + its n-gram rows (batch size x 8 B): 128 B covers a chunk of up to 10 requests
ROT_META_BYTES_PER_ROW = 128
_ROT = {"row_bytes": 0, "sub_rows": 2048}


def rotate_requests(fb: Any, k: int) -> Tuple[Any, int]:
    """``(fb_rot, base)``: the multi-request EXTEND chunk ``fb`` with the requests before request ``k`` moved behind the others --
    order ``[rk, rk+1, ..., r0, ..., rk-1]``, the token rows of each request moving with it (``base`` = the rows of r0..rk-1 =
    the offset of rk). The wavefront cuts a multi-request chunk inside its FIRST request (:func:`multi_cuts`); a chunk of short
    requests + one long chunked request (7xc5b ``rid_rows=771b674a:131,b005a462:25,8d303263:16128``) has none there, and a cut
    inside a later request would put the track grid ``(cut - offset) % chunk`` off (``track_grid``: the offset 156 of that
    request is not a multiple of 64). Rotated, the long request starts at row 0: the cut is the usual one (a multiple of the
    sub-chunk, hence of the chunk grid) and the existing :func:`build_children_multi_k` runs unchanged. Requests are independent
    (their own KV rows, slots, states), so the layer loop of the rotated chunk gives the same rows per request;
    :func:`cat_unrotated` puts the output back. ``fb`` itself is untouched. Raises :class:`ForwardBatchSplitRefused`."""
    why = multi_refusal(fb)
    if why is not None:
        raise ForwardBatchSplitRefused(why)
    ext = _host_int_list(fb.extend_seq_lens_cpu)
    pre = _host_int_list(fb.extend_prefix_lens_cpu)
    bs, T = len(ext), int(fb.input_ids.shape[0])
    if not 0 < k < bs:
        raise ForwardBatchSplitRefused("multi_rotate_k", f"k={k} bs={bs}")
    if fb.positions is None or int(fb.positions.shape[-1]) != T or int(fb.out_cache_loc.shape[0]) != T:
        raise ForwardBatchSplitRefused("token_fields")
    base = sum(ext[:k])
    r = _child_copy(fb)   # nemochonk-1222: the rotated rows are no longer the parent's: its per-forward caches stay behind
    for name in _TOKEN_FIELDS + _TOKEN_LAST_AXIS:
        v = getattr(fb, name, None)
        if v is not None:
            setattr(r, name, _roll_rows(v, base))
    for name in _PARENT_ONLY:
        if hasattr(r, name):
            setattr(r, name, None)
    for name in _ROLL_REQ:
        v = getattr(fb, name, None)
        if v is not None:
            setattr(r, name, _roll_req(v, k))
    turn = getattr(fb, "pdflip_turn_tracks", None)
    if turn is not None and len(turn):
        r.pdflip_turn_tracks = turn.rolled(k) if turn.geometry_matches(bs, pre, ext) else None
    if fb.extend_start_loc is not None:
        sl = fb.extend_start_loc
        if isinstance(sl, torch.Tensor):
            r.extend_start_loc = torch.cat([sl[k:] - int(base), sl[:k] + int(T - base)])
        else:
            starts = list(sl)
            r.extend_start_loc = [int(x) - base for x in starts[k:]] + [int(x) + T - base for x in starts[:k]]
    r.forward_metadata_ready = False
    r.forward_metadata_planned_bs = None
    r.forward_metadata_planned_num_tokens = None
    r.forward_metadata_replan_equivalent = False
    if _host_int_list(r.extend_seq_lens_cpu) != ext[k:] + ext[:k] or _host_int_list(r.extend_prefix_lens_cpu) != pre[k:] + pre[:k] \
            or int(r.input_ids.shape[0]) != T or int(r.seq_lens_sum) != int(fb.seq_lens_sum):
        raise ForwardBatchSplitRefused("meta:rotate", f"ext {r.extend_seq_lens_cpu} want {ext[k:] + ext[:k]}")
    return r, base


def multi_front_on() -> bool:
    """FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT (default on): a multi-request chunk whose first request holds no cut is cut inside its
    longest request, moved to the front (:func:`rotate_requests`)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def multi_choose(fb: Any, cuts_rt: Sequence[int], a0: int, min_rows: int = 0) -> Tuple[List[int], Optional[Tuple[int, Any, int]]]:
    """``(cuts, front)`` of a multi-request chunk: the cuts inside its first request (the runtime's cuts, else range A's), and
    ``front = None``; when the first request holds none, the longest request moved to the front (``front = (k, fb_rot, base)``,
    :func:`rotate_requests`) with the same cuts inside it. ``([], None)`` = no cut: ``multi_first_short``. Raises
    :class:`ForwardBatchSplitRefused` for a chunk the rotation cannot carry."""
    cuts = multi_cuts(fb, cuts_rt, min_rows) or multi_cuts(fb, [a0], min_rows)
    if cuts:
        return cuts, None
    k = multi_front(fb)
    if k <= 0 or not multi_front_on():
        return [], None
    fb_rot, base = rotate_requests(fb, k)
    cuts = multi_cuts(fb_rot, cuts_rt, min_rows) or multi_cuts(fb_rot, [a0], min_rows)
    return (cuts, (k, fb_rot, base)) if cuts else ([], None)


def _slice_req(v: Any, n: int) -> Any:
    if isinstance(v, torch.Tensor) and v.dim() >= 1 and int(v.shape[0]) >= n:
        return v[:n]
    if isinstance(v, (list, tuple)) and len(v) >= n:
        return type(v)(v[:n]) if isinstance(v, tuple) else list(v[:n])
    return v


def _set_first(v: Any, value: int) -> Any:
    """A copy of the per-request ``v`` with its first entry = ``value`` (no host read of a device tensor)."""
    if isinstance(v, torch.Tensor):
        out = v.clone()
        out.reshape(-1)[0] = int(value)
        return out
    if isinstance(v, (list, tuple)):
        out = [int(x) for x in v]
        out[0] = int(value)
        return out
    return v


def build_children_multi(fb: Any, m: int, *, track_chunk: Optional[int] = None) -> Tuple[Any, Any]:
    """``(fb_a, fb_b)`` of a multi-request EXTEND chunk cut at row ``m`` inside its first request r0 (``0 < m < T0``): A = r0's
    first ``m`` rows alone (prefix p0) -- the one-request chunk the scheduler builds at chunk size m; B = the same requests as
    the parent with r0 continuing at prefix p0 + m (its rest T0 - m) and every other request whole. B's r0 reads A's KV and
    state (A's layer l runs before B's layer l, the wavefront's order); the other requests depend on nothing of A.

    formb178d (77a94990f, ``boot_..._1029_021322``): the ten latte-bs6 chunks of 4197-4388 rows (``#969 EXTENT``:
    the rest of one 4k prompt + the head of the next) ran ``mode=sequential reason=batch_size`` at 1252-1384 ms -- the
    one-request wavefront of the same boot ran 6848-10176 rows in 1263-1725 ms. Raises :class:`ForwardBatchSplitRefused`."""
    why = multi_refusal(fb)
    if why is not None:
        raise ForwardBatchSplitRefused(why)
    T = int(fb.input_ids.shape[0])
    ext = _host_int_list(fb.extend_seq_lens_cpu)
    pre = _host_int_list(fb.extend_prefix_lens_cpu)
    bs = len(ext)
    t0, p0 = int(ext[0]), int(pre[0])
    if not (0 < m < t0):
        raise ForwardBatchSplitRefused("multi_split_rows", f"m={m} T0={t0}")
    if fb.positions is None or int(fb.positions.shape[-1]) != T or int(fb.out_cache_loc.shape[0]) != T:
        raise ForwardBatchSplitRefused("token_fields")
    track_owner, track_seqlens, parent_track = None, (None, None), None
    if fb.mamba_track_mask is not None and fb.mamba_track_seqlens is not None:
        if track_chunk is None:
            raise ForwardBatchSplitRefused("track_chunk_size")
        seqlen, on = _track_entry(fb)
        if on:
            track_owner, track_seqlens = track_plan(p0, t0, m, seqlen, int(track_chunk))
            parent_track = (seqlen, int(track_chunk))
    a, b = _child_copy(fb), _child_copy(fb)   # nemochonk-1222: without the parent's per-forward caches
    a.pdflip_turn_tracks, b.pdflip_turn_tracks = _turn_halves(fb, m)
    for name in _TOKEN_FIELDS:
        v = getattr(fb, name)
        setattr(a, name, v[..., :m] if name == "positions" else v[:m])
        setattr(b, name, v[..., m:] if name == "positions" else v[m:])
    for name in _TOKEN_LAST_AXIS:
        v = getattr(fb, name, None)
        if v is not None:
            setattr(a, name, v[..., :m])
            setattr(b, name, v[..., m:])
    for c in (a, b):
        for name in _PARENT_ONLY:
            if hasattr(c, name):
                setattr(c, name, None)
        c.forward_metadata_ready = False
        c.forward_metadata_planned_bs = None
        c.forward_metadata_planned_num_tokens = None
        c.forward_metadata_replan_equivalent = False
    # A: r0's first m rows alone
    a.batch_size = 1
    for name in _PER_REQ_A:
        if hasattr(fb, name):
            setattr(a, name, _slice_req(getattr(fb, name), 1))
    a.extend_num_tokens = m
    a.extend_seq_lens = _one(_slice_req(fb.extend_seq_lens, 1), m)
    a.extend_seq_lens_cpu = [m]
    a.extend_prefix_lens = _one(_slice_req(fb.extend_prefix_lens, 1), p0)
    a.extend_prefix_lens_cpu = [p0]
    a.extend_start_loc = _one(_slice_req(fb.extend_start_loc, 1), 0) if fb.extend_start_loc is not None else None
    a.seq_lens = _one(_slice_req(fb.seq_lens, 1), p0 + m)
    a.seq_lens_cpu = _one(_slice_req(fb.seq_lens_cpu, 1), p0 + m)
    a.seq_lens_sum = p0 + m
    if fb.orig_seq_lens is not None:
        a.orig_seq_lens = _one(_slice_req(fb.orig_seq_lens, 1), p0 + m)
    if fb.extend_logprob_start_lens_cpu is not None:
        a.extend_logprob_start_lens_cpu = [m]
    if fb.num_token_non_padded is not None:
        a.num_token_non_padded = _one(fb.num_token_non_padded, m)
    if fb.num_token_non_padded_cpu is not None:
        a.num_token_non_padded_cpu = m
    # B: the parent's requests, r0 continuing at p0 + m with T0 - m rows (its seq_lens unchanged: p0 + T0)
    b.extend_num_tokens = T - m
    b.extend_seq_lens = _set_first(fb.extend_seq_lens, t0 - m)
    b.extend_seq_lens_cpu = [t0 - m] + [int(x) for x in ext[1:]]
    b.extend_prefix_lens = _set_first(fb.extend_prefix_lens, p0 + m)
    b.extend_prefix_lens_cpu = [p0 + m] + [int(x) for x in pre[1:]]
    if fb.extend_start_loc is not None:
        if isinstance(fb.extend_start_loc, torch.Tensor):
            sl = fb.extend_start_loc - int(m)
            sl.reshape(-1)[0] = 0
            b.extend_start_loc = sl
        else:
            b.extend_start_loc = [0] + [int(x) - int(m) for x in list(fb.extend_start_loc)[1:]]
    if fb.extend_logprob_start_lens_cpu is not None:
        b.extend_logprob_start_lens_cpu = [t0 - m] + list(fb.extend_logprob_start_lens_cpu)[1:]
    if fb.num_token_non_padded is not None:
        b.num_token_non_padded = _one(fb.num_token_non_padded, T - m)
    if fb.num_token_non_padded_cpu is not None:
        b.num_token_non_padded_cpu = T - m
    # the mamba radix track of r0 (the other requests' tracks stay on B unchanged)
    if fb.mamba_track_mask is not None:
        if track_owner == 0:
            a.mamba_track_indices = _slice_req(fb.mamba_track_indices, 1)
            a.mamba_track_mask = _slice_req(fb.mamba_track_mask, 1)
            a.mamba_track_seqlens = _slice_req(fb.mamba_track_seqlens, 1)
            if track_seqlens[0] != parent_track[0]:
                a.mamba_track_seqlens = _one(a.mamba_track_seqlens, track_seqlens[0])
            mk = fb.mamba_track_mask.clone()
            mk.reshape(-1)[0] = False
            b.mamba_track_mask = mk
            # formhp-wf1b5-1114: the plain-list mirrors follow the tensors (A = r0's entry with A's track seqlen, B = the parent's with r0 off)
            _set_mirrors(a, fb, carries=True, first_only=True, seqlen=track_seqlens[0])
            _set_mirrors(b, fb, carries=True, clear_first=True)
        else:
            a.mamba_track_indices = None
            a.mamba_track_mask = None
            a.mamba_track_seqlens = None
            _set_mirrors(a, fb, carries=False)  # B keeps the parent's tracks and its mirrors unchanged
    for name in ("mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices"):
        setattr(b, name, None)  # the runner applied them before the forward; B never repeats a slot operation
    bad = multi_violation(fb, a, b, m) or _turn_violation((a, b))
    if bad is not None:
        raise ForwardBatchSplitRefused(f"meta:{bad[0]}", bad[1])
    return a, b


def multi_violation(fb: Any, a: Any, b: Any, m: int) -> Optional[Tuple[str, str]]:
    """The cheap host check of a multi-request cut: A = r0's first m rows (prefix p0, one request, r0's slot), B = every
    request of the parent with r0 at p0 + m and the others unchanged, rows add up, B repeats no slot operation, at most one
    child tracks r0."""
    T = int(fb.input_ids.shape[0])
    ext = _host_int_list(fb.extend_seq_lens_cpu)
    pre = _host_int_list(fb.extend_prefix_lens_cpu)
    t0, p0 = ext[0], pre[0]
    if _host_int_list(a.extend_seq_lens_cpu) != [m] or int(a.extend_num_tokens) != m or int(a.input_ids.shape[0]) != m:
        return "rows", f"A: extend {a.extend_seq_lens_cpu} tokens {a.extend_num_tokens} want {m}"
    want_b = [t0 - m] + ext[1:]
    if _host_int_list(b.extend_seq_lens_cpu) != want_b or int(b.extend_num_tokens) != T - m \
            or int(b.input_ids.shape[0]) != T - m or sum(want_b) != T - m:
        return "rows", f"B: extend {b.extend_seq_lens_cpu} want {want_b}"
    if _host_int_list(a.extend_prefix_lens_cpu) != [p0] or int(a.seq_lens_sum) != p0 + m:
        return "prefix", f"A: prefix {a.extend_prefix_lens_cpu} seq_lens_sum {a.seq_lens_sum} want {p0}/{p0 + m}"
    if _host_int_list(b.extend_prefix_lens_cpu) != [p0 + m] + pre[1:]:
        return "prefix", f"B: prefix {b.extend_prefix_lens_cpu} want {[p0 + m] + pre[1:]}"
    if int(b.seq_lens_sum) != int(fb.seq_lens_sum):
        return "prefix", f"B: seq_lens_sum {b.seq_lens_sum} != parent {fb.seq_lens_sum}"
    sl = _host_int_list(a.seq_lens_cpu)
    if sl is not None and sl != [p0 + m]:
        return "prefix", f"A: seq_lens_cpu {sl} want {[p0 + m]}"
    if int(getattr(a, "batch_size", 0) or 0) != 1 or int(getattr(b, "batch_size", 0) or 0) != len(ext):
        return "slot", f"batch sizes A={getattr(a, 'batch_size', None)} B={getattr(b, 'batch_size', None)} want 1/{len(ext)}"
    if b.req_pool_indices is not fb.req_pool_indices:
        return "slot", "B: req_pool_indices is not the parent's"
    ra = a.req_pool_indices
    if ra is None or int(ra.shape[0] if isinstance(ra, torch.Tensor) else len(ra)) != 1:
        return "slot", "A: not exactly r0's slot"
    for fname in ("mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices"):
        if getattr(b, fname, None) is not None:
            return "slot", f"B carries {fname}"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the mamba radix track of a cut chunk (formhp-wavefix-1026)
# ---------------------------------------------------------------------------------------------------------------------
def gdn_track_target(lens: int, n: int, chunk: int) -> Optional[Tuple[str, int, int]]:
    """What a GDN extend chunk of ``n`` tokens copies to the track slot for a track length ``lens`` (= track seqlen - the chunk's
    prefix) -- the host mirror of ``MambaAttnBackendBase._init_track_ssm_indices`` (GDN: ``num_h_states = (n - 1) // chunk + 1``)
    and ``_init_track_conv_indices`` (``aligned_len = lens // chunk * chunk``): ``(kind, ssm_pos, conv_pos)`` with positions
    relative to the chunk's first token -- ``kind='final'``: ``lens % chunk == 0``, the chunk's last_recurrent_state (position
    ``n``); ``kind='h'``: the intermediate ``h[lens // chunk]`` (position ``lens // chunk * chunk``). None = the h index is out
    of range for this chunk (the gather the kernel would run asserts on the device: IndexKernel ``index out of bounds``)."""
    conv = (lens // chunk) * chunk
    if lens < 0:
        return None
    if lens % chunk == 0:
        return ("final", n, conv)
    idx = lens // chunk
    if not (0 <= idx < (n - 1) // chunk + 1):
        return None
    return ("h", idx * chunk, conv)


def track_plan(p: int, T: int, m: int, seqlen: int, chunk: int) -> Tuple[int, Tuple[int, int]]:
    """``(owner, (seqlen_a, seqlen_b))``: the range that holds the unsplit chunk's tracked state and the track seqlen each range's
    backend gets (only the owner's is used). The unsplit chunk ``[p, p + T)`` tracks ``gdn_track_target(seqlen - p, T, chunk)``;
    the owner is the range whose own kernel reproduces that state:

    * boundary ``t`` (relative to p) with ``t < m`` -> A, seqlen unchanged (A's ``h[t / chunk]`` is the same state: A starts at p);
    * ``t == m`` -> A, seqlen ``p + m``: the state is A's LAST state (its last_recurrent_state). The unchanged seqlen there was the
      formb63 crash: ``lens = seqlen - p > m`` unaligned -> ``h[m / chunk]`` of an A with only ``m / chunk`` intermediate states
      (extend 2093 at prefix 21056, m = 2048, track seqlen 23149: h index 32 of 32 -> device assert);
    * ``t > m`` -> B (prefix p + m), seqlen unchanged; needs ``m % chunk == 0`` (B's chunk grid starts at p + m), else refused.

    Raises :class:`ForwardBatchSplitRefused` for a track the cut cannot reproduce: ``track_parent`` (the unsplit chunk's own index
    is out of range), ``track_aligned_mid`` (an aligned track length short of the chunk end: the unsplit kernel copies its last
    state but tracks the conv window at ``t`` -- one range cannot hold both), ``track_grid`` (B owns it, m off the chunk grid)."""
    tgt = gdn_track_target(seqlen - p, T, chunk)
    if tgt is None:
        raise ForwardBatchSplitRefused("track_parent", f"p={p} T={T} track_seqlen={seqlen} chunk={chunk}")
    kind, t, conv = tgt
    if kind == "final" and conv != T:
        raise ForwardBatchSplitRefused("track_aligned_mid", f"p={p} T={T} track_seqlen={seqlen} chunk={chunk}")
    if t < m:
        return 0, (seqlen, seqlen)
    if t == m:
        return 0, (p + m, seqlen)
    if m % chunk:
        raise ForwardBatchSplitRefused("track_grid", f"m={m} chunk={chunk} p={p} T={T} track_seqlen={seqlen}")
    return 1, (seqlen, seqlen)


def _host_int_list(v: Any) -> Optional[List[int]]:
    """A host list of ints from a list / CPU tensor (None for a device tensor: never read here)."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        if v.device.type != "cpu":
            return None
        return [int(x) for x in v.reshape(-1).tolist()]
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return [int(v)]


def split_violation(fb: Any, a: Any, b: Any, m: int, *, track: Optional[Tuple[int, int]] = None,
                    track_owner: Optional[int] = None,
                    track_seqlens: Tuple[Optional[int], Optional[int]] = (None, None)) -> Optional[Tuple[str, str]]:
    """The cheap host check of a cut (formhp-wavefix-1026): ``None`` when the two child batches are two consecutive one-request
    chunks of the parent whose linear-attention metadata the backends will build in range; else ``(invariant, detail)``. Reads
    host values only (CPU lens, shapes, the track seqlen read once by :func:`build_children`) -- no device sync.

    Invariants: ``rows`` (A has m rows, B T - m, both > 0, every token field of each child has its rows: cu_seqlens [0, n] of
    each child is monotone and sums to the rows), ``prefix`` (A at the parent's prefix p, B at p + m, seq_lens = prefix + rows:
    B continues A, so B has an initial state -- has_initial_state = prefix > 0), ``slot`` (one request: both children run on
    the parent's request slot, the slot's clear / copy-on-write ran once before the forward and B repeats none of it), ``track``
    (at most one child tracks; the owner's own kernel copies the parent's tracked state -- same absolute ssm and conv position --
    with its h index in range)."""
    T = int(fb.input_ids.shape[0])
    p_list = _host_int_list(fb.extend_prefix_lens_cpu)
    if not p_list or len(p_list) != 1:
        return "prefix", f"parent extend_prefix_lens_cpu={fb.extend_prefix_lens_cpu!r}"
    p = p_list[0]
    for i, (c, n, prefix) in enumerate(((a, m, p), (b, T - m, p + m))):
        name = "AB"[i]
        if n <= 0:
            return "rows", f"{name}: n={n} (T={T} m={m})"
        ext = _host_int_list(c.extend_seq_lens_cpu)
        if ext != [n] or int(c.extend_num_tokens) != n:
            return "rows", f"{name}: extend_seq_lens_cpu={ext} extend_num_tokens={c.extend_num_tokens} want {n}"
        for fname in ("input_ids", "out_cache_loc"):
            v = getattr(c, fname, None)
            if v is not None and int(v.shape[0]) != n:
                return "rows", f"{name}: {fname} rows={int(v.shape[0])} want {n}"
        for fname in ("positions",) + _TOKEN_LAST_AXIS:
            v = getattr(c, fname, None)
            if v is not None and int(v.shape[-1]) != n:
                return "rows", f"{name}: {fname} rows={int(v.shape[-1])} want {n}"
        if _host_int_list(c.extend_prefix_lens_cpu) != [prefix]:
            return "prefix", f"{name}: extend_prefix_lens_cpu={c.extend_prefix_lens_cpu!r} want {prefix}"
        sl = _host_int_list(c.seq_lens_cpu)
        if sl is not None and sl != [prefix + n]:
            return "prefix", f"{name}: seq_lens_cpu={sl} want {prefix + n}"
        if int(c.seq_lens_sum) != prefix + n:
            return "prefix", f"{name}: seq_lens_sum={c.seq_lens_sum} want {prefix + n}"
        if int(getattr(c, "batch_size", 1) or 0) != 1:
            return "slot", f"{name}: batch_size={getattr(c, 'batch_size', None)}"
        if c.req_pool_indices is not fb.req_pool_indices:
            return "slot", f"{name}: req_pool_indices is not the parent's (one request, one state slot)"
    if p + m <= 0:
        return "prefix", f"B prefix {p + m}: B would start without its initial state (A's)"
    for fname in ("mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices"):
        if getattr(b, fname, None) is not None:
            return "slot", f"B carries {fname}: the slot operation would run twice"
    carriers = [i for i, c in enumerate((a, b)) if getattr(c, "mamba_track_mask", None) is not None
                or getattr(c, "mamba_track_indices", None) is not None]
    # formhp-wf1b5-1114: a child's plain-list track mirrors exist only where its track tensors do (a stale parent list on a child that
    # carries no track would make host readers (formhp_pf2b_pools.track_cuts) see a track the child does not run)
    for i, c in enumerate((a, b)):
        if getattr(c, "mamba_track_mask", None) is None and (getattr(c, "mamba_track_mask_cpu", None) is not None
                                                             or getattr(c, "mamba_track_seqlens_cpu", None) is not None):
            return "track_mirror", f"child {'AB'[i]} carries track mirrors without a track mask"
    if track is None:
        if carriers:
            return "track", f"children {carriers} carry a track the parent does not run"
        return None
    seqlen, chunk = track
    if carriers != [track_owner]:
        return "track", f"track carried by {carriers}, owner {track_owner}"
    parent = gdn_track_target(seqlen - p, T, chunk)
    n_o, prefix_o = (m, p) if track_owner == 0 else (T - m, p + m)
    own_seqlen = track_seqlens[track_owner]
    mine = gdn_track_target(own_seqlen - prefix_o, n_o, chunk) if own_seqlen is not None else None
    detail = (f"owner={'AB'[track_owner]} p={p} T={T} m={m} chunk={chunk} track_seqlen={seqlen} child_seqlen={own_seqlen} "
              f"parent={parent} child={mine}")
    if parent is None or mine is None:
        return "track", detail
    if (p + parent[1], p + parent[2]) != (prefix_o + mine[1], prefix_o + mine[2]):
        return "track", detail
    if not (0 <= mine[2] <= n_o):
        return "track", detail
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the children's attention backends (one instance per range: a backend holds ONE forward's metadata)
# ---------------------------------------------------------------------------------------------------------------------
_BACKEND_FACTORY: Optional[Callable[[], Any]] = None
_CHILD_BACKENDS: Optional[List[Any]] = None
_BACKEND_REFUSED: Optional[str] = None


def set_backend_factory(factory: Optional[Callable[[], Any]]) -> None:
    """The host's ``ModelRunner._get_attention_backend`` (registered at Form B construction); the two child backends are built
    from it on the first wavefront round."""
    global _BACKEND_FACTORY, _CHILD_BACKENDS, _BACKEND_REFUSED
    _BACKEND_FACTORY = factory
    _CHILD_BACKENDS = None
    _BACKEND_REFUSED = None
    _SIDE_CHILD[0] = _SIDE_CHILD[1] = None


#: formhp-pdconc1b-ts-1029: the wavefront children of the PREFILL SIDE THREAD (formhp_pdconc_tsafe.side_context) are a set of
#: their own, built under the side lane: the main set shares lane None's float workspace with the decode's backend (the children
#: run one at a time beside the main forward -- the baton -- so sharing is right on one thread), and a wavefront chunk on the side
#: thread runs WHILE the decode replays on the scheduler thread. ``[backends, refused]``.
_SIDE_CHILD: List[Any] = [None, None]


def _side_child_backends(k: int) -> Tuple[Optional[List[Any]], Optional[str]]:
    have, refused = _SIDE_CHILD
    if have is not None and len(have) >= k:
        return have[:k], None
    if refused is not None:
        return None, refused
    if _BACKEND_FACTORY is None:
        return None, "no_backend_factory"
    have = list(have or [])
    try:
        # inside side_context the lane scope is already the side lane: get_buffer hands these the SIDE workspace (shared with
        # the side backend, which the wavefront replaces for the chunk -- the main path's arrangement, one lane over)
        built = [_BACKEND_FACTORY() for _ in range(k - len(have))]
        owner = getattr(_BACKEND_FACTORY, "__self__", None)
        for b in built:
            for name in ("prefill_attention_backend_str", "decode_attention_backend_str"):
                if owner is not None and hasattr(owner, name):
                    setattr(b, name, getattr(owner, name))
    except Exception as exc:  # noqa: BLE001 -- named, for the rest of the process
        _SIDE_CHILD[1] = f"side_child_backend:{type(exc).__name__}"
        logger.warning("%s side-thread child attention backends could not be built (%s: %s); side chunks run sequentially",
                       MARK, type(exc).__name__, str(exc)[:300])
        return None, _SIDE_CHILD[1]
    _SIDE_CHILD[0] = have + built
    logger.info("%s side thread: %d child attention backends on the side lane (+%d now)", MARK, len(_SIDE_CHILD[0]), len(built))
    return _SIDE_CHILD[0][:k], None


def child_backends(k: int = 2) -> Tuple[Optional[List[Any]], Optional[str]]:
    """``([backend_0, .., backend_{k-1}], None)`` or ``(None, reason)``. Built on demand (formhp-pfpipe-1027: K ranges need K);
    a failed build is refused for the process (named). On the prefill side thread: the side lane's own set."""
    global _CHILD_BACKENDS, _BACKEND_REFUSED
    k = max(2, int(k))
    try:
        from flliper.srt.formhp_pdconc_tsafe import in_side_context

        if in_side_context():
            return _side_child_backends(k)
    except ImportError:  # pragma: no cover
        pass
    if _CHILD_BACKENDS is not None and len(_CHILD_BACKENDS) >= k:
        return _CHILD_BACKENDS[:k], None
    if _BACKEND_REFUSED is not None:
        return None, _BACKEND_REFUSED
    if _BACKEND_FACTORY is None:
        return None, "no_backend_factory"
    have = list(_CHILD_BACKENDS or [])
    before = None
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            before = torch.cuda.memory_allocated()
        built = [_BACKEND_FACTORY() for _ in range(k - len(have))]
        owner = getattr(_BACKEND_FACTORY, "__self__", None)  # the runner: the per-mode names model dispatch reads (init_attention_backend)
        for b in built:
            for name in ("prefill_attention_backend_str", "decode_attention_backend_str"):
                if owner is not None and hasattr(owner, name):
                    setattr(b, name, getattr(owner, name))
    except Exception as exc:  # noqa: BLE001 -- named, for the rest of the process
        if have:
            logger.warning("%s %d more child attention backends could not be built (%s: %s); chunks run with %d ranges",
                           MARK, k - len(have), type(exc).__name__, str(exc)[:300], len(have))
            return None, f"child_backend_k{k}:{type(exc).__name__}"
        _BACKEND_REFUSED = f"child_backend:{type(exc).__name__}"
        logger.warning("%s child attention backends could not be built (%s: %s); every prefill chunk runs sequentially",
                       MARK, type(exc).__name__, str(exc)[:300])
        return None, _BACKEND_REFUSED
    mib = 0.0
    if before is not None:
        mib = (torch.cuda.memory_allocated() - before) / 2**20
    _CHILD_BACKENDS = have + built
    logger.info("%s on: %d child attention backends %s built (+%d now, +%.1f MiB allocated); prefill chunks run as up to %d "
                "ranges in a wavefront", MARK, len(_CHILD_BACKENDS), type(built[0]).__name__ if built else "-", len(built), mib,
                len(_CHILD_BACKENDS))
    return _CHILD_BACKENDS[:k], None
