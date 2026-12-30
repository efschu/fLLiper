# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RESIDENCY (residency-1109): does the 5090 hold the RIGHT experts?

Why. V64 measured the host share of the decode lookups in quiet minutes at ~45 % against an upper bound of ~57 % (the top-111 experts per layer of the
heat file), a gap of ~11 points; under broad load 33 %. Two things were missing to read that gap: the IDENTITIES of the experts resident on the 5090
(no log line names them) and a heat that counts DECODE only (the heat file counts prefill and warm-up too: 355 M lookups against 43 M in TIER-HITS).

What it does. One line per ``every`` committed swap jobs (EVENT-driven: ``CascadeSwapDriver._commit_finish`` -> :meth:`Residency.on_commit`; never in the
decode round path, never on a timer)::

    FORMHP-RESIDENCY rank=0 job=<id> jobs=<n> moves=<since the last line> k_mean=<host slots per layer> cover_p50_pct=<> cover_min_pct=<>@L<layer>
        resident_pct=<> obergrenze_pct=<> gap_pts=<> decode_lookups=<> win_lookups=<> resident_win_pct=<> ober_win_pct=<> hit_cum_pct=<>
        cover_pct=<48 per-layer values> (legend)

* ``cover`` (per layer) = share of the host-resident experts of the layer that are among its top-K by DECODE heat (K = host slots of that layer, i.e. the
  residents' number; a layer with fewer than K experts with any decode lookup ranks only those: K' = min(K, nonzero experts), zero-heat residents never
  count as hits). ``cover_p50_pct`` / ``cover_min_pct`` over the layers.
* ``resident_pct`` = share of all decode lookups (cumulative since boot) that fall on cells resident NOW on the host; ``obergrenze_pct`` = share the
  per-layer top-K cells (same K) hold. ``gap_pts`` = obergrenze - resident. ``*_win_*`` = the same over the window since the previous line (the top-K
  SETS stay those of the cumulative decode heat: a window's own top-K would be fitted to its few lookups and overstate the bound).
  ``hit_cum_pct`` = the executor's own cumulative host share of the decode lookups (``tier_lookups``, what FORMHP-TIER-HITS windows), the directly
  comparable measured number.

Decode-only heat: ``HeatRecorder.counts`` (the heat file) takes prefill windows too (``ExecutorObserver.prefill_counts``). That path now ALSO books the
same row in ``HeatRecorder.prefill_acc`` (one numpy add per prefill window, off the decode drain); the decode heat is ``counts - prefill_acc``, computed
here on the commit thread. Cost in the decode round path: zero. Warm-up decode rounds, if any, still count as decode (not separable here).

residency2-1110 (M0): ``cover`` above ranks against the CUMULATIVE decode heat since boot, but the
cascade plans by the DECAYED heat (``executor.heat``, decayed LFU). With a warm-up profile that differs from the load (7xc3c: 69 % of the decode
lookups came from the warm-up) the cumulative reference measures the similarity to the warm-up, not the placement (59 of 59 lines had
``resident_win_pct`` > ``ober_win_pct``). Two new reference-correct fields (the old ones stay, ``cover_p50_pct`` is now REPORTED only):

* ``cover_live_p50_pct`` / ``cover_live_min_pct`` = the same cover, but against the top-K (K' = min(K, nonzero experts)) by ``executor.heat``, the heat
  the placement follows. THIS is the acceptance number (>= 85).
* ``ober_own_win_pct`` = share of the window lookups on the WINDOW'S OWN per-layer top-K (the upper bound of that window, an oracle per window as in
  vLLM RFC #38256); ``rel_win`` = ``resident_win_pct / ober_own_win_pct`` (>= 0.85).

Cost of a line: 48 stable argsorts of 512 + a few masked sums on ``[L, E]``, ~1-3 ms once per ``every`` jobs (~1 line per 30 s at the 7xb4 job rate).

Switch: ``FLLIPER_FORMHP_RESIDENCY`` (committed jobs per line, default 16, 0 = off). Fremdprojekte: none (numpy over the executor's own tables and the
heat recorder's counters). Never raises."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-RESIDENCY"
ENV = "FLLIPER_FORMHP_RESIDENCY"
DEFAULT_EVERY = 16
#: residency2-1110: the newest emitted line's acceptance numbers (None until the first line) -- read by FEATURE-EFFECT back-by-heat (swap_cascade) as its
#: benefit figure beside the correction-move rate; written on the commit thread only, read as a whole dict (a stale read is harmless: a report)
LAST: dict = {}
HOST_TIER = 0   # formhp_placement.TIER_HOST (kept literal: stdlib+numpy only, same value pinned by a test)

LEGEND = ("(cover = residents among the top-K cells per layer by DECODE heat, K = host slots of the layer; resident_pct / obergrenze_pct = share of the "
          "decode lookups on the resident cells / on the top-K cells; *_win_* = window since the last line with the cumulative top-K sets; "
          "hit_cum_pct = executor tier_lookups host share; prefill excluded via HeatRecorder.prefill_acc; cover_p50 = against the CUMULATIVE heat, REPORTED only; "
          "cover_live = residents among the top-K by executor.heat = the decayed heat the placement follows (acceptance, >= 85); ober_own_win = share "
          "of the window lookups on the window's own top-K, rel_win = resident_win / ober_own_win)")


def every_from_env(default: int = DEFAULT_EVERY) -> int:
    try:
        from flliper.srt.environ import envs

        reg = getattr(envs, ENV, None)
        if reg is not None:
            return max(0, int(reg.get()))
    except Exception:  # noqa: BLE001 -- bare unit test without the env registry
        pass
    try:
        raw = os.environ.get(ENV, "")
        return max(0, int(float(raw))) if raw.strip() else int(default)
    except ValueError:
        return int(default)


class Residency:
    """Per-N-commits residency line over the cascade executor's tables and the heat recorder's decode heat. Never raises (an instrument)."""

    def __init__(self, executor: Any, recorder: Any, *, every: int = DEFAULT_EVERY, rank: int = 0,
                 emit: Optional[Callable[[str], None]] = None) -> None:
        self.executor = executor
        self.recorder = recorder
        self.every = max(1, int(every))
        self.rank = int(rank)
        self.emit = emit if emit is not None else logger.info
        self.jobs = 0            # committed jobs since the last attempt
        self.jobs_total = 0
        self.moves = 0           # moves since the last EMITTED line
        self.lines = 0
        self.skipped = 0
        self._prev: Optional[np.ndarray] = None   # decode heat at the last emitted line

    def on_line(self) -> str:
        return (f"{MARK} ON: one line every {self.every} committed swap jobs (event-driven on the commit thread, never in the decode round path) with the "
                f"cover of the host-resident experts among the top-K by DECODE heat per layer, p50/min, resident_pct vs obergrenze_pct and the moves since "
                f"the last line ({ENV}=0 = off)")

    def on_commit(self, moves: int = 0, job_id: Any = None, line: bool = True) -> Optional[str]:
        """One committed swap job. ``moves`` = its move count. Returns the line when this job closed a window. ``line`` = False (nemochonk-1223): counted, no line now -- a
        caller that commits every few rounds has its own idea of how often it pays for one; the window stays open and closes with the next job that may."""
        try:
            self.jobs += 1
            self.jobs_total += 1
            self.moves += max(0, int(moves))
            if self.jobs < self.every or not line:
                return None
            self.jobs = 0
            return self._line(job_id)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the commit
            self.skipped += 1
            logger.debug("%s failed: %s", MARK, exc)
            return None

    def compute(self) -> Optional[dict]:
        """The numbers (also for tests); None when there is no decode heat or no tables."""
        dec = getattr(self.recorder, "decode_counts", None)
        tables = getattr(self.executor, "tables", None)
        if dec is None or tables is None:
            return None
        D = np.asarray(dec(), dtype=np.float64)
        T = np.asarray(tables.tier_of)
        L, E = min(D.shape[0], T.shape[0]), min(D.shape[1], T.shape[1])
        D, host = D[:L, :E], (T[:L, :E] == HOST_TIER)
        total = float(D.sum())
        if L == 0 or total <= 0.0:
            return None
        K = host.sum(axis=1)
        top = np.zeros((L, E), dtype=bool)
        cover: List[float] = []
        for l in range(L):
            k = int(K[l])
            nnz = int(np.count_nonzero(D[l] > 0))
            kk = min(k, nnz)
            if kk <= 0:
                cover.append(float("nan"))
                continue
            order = np.argsort(-D[l], kind="stable")[:kk]
            top[l, order] = True
            cover.append(float(host[l, order].sum()) / kk)
        res = float(D[host].sum())
        ober = float(D[top].sum())
        prev = self._prev if (self._prev is not None and self._prev.shape == D.shape and not bool((D < self._prev).any())) else np.zeros_like(D)      # (counts that fell: the recorder began anew)
        W = np.maximum(D - prev, 0.0)
        wtot = float(W.sum())
        # residency2-1110 M0: cover against the heat the PLACEMENT follows (executor.heat, decayed LFU) and the window's own upper bound.
        live_cover = self._live_cover(host, K, L, E)
        own = np.zeros((L, E), dtype=bool)
        if wtot > 0:
            for l in range(L):
                kk = min(int(K[l]), int(np.count_nonzero(W[l] > 0)))
                if kk > 0:
                    own[l, np.argsort(-W[l], kind="stable")[:kk]] = True
        ober_own_win = (100.0 * float(W[own].sum()) / wtot) if wtot > 0 else float("nan")
        res_win = (100.0 * float(W[host].sum()) / wtot) if wtot > 0 else float("nan")
        rel_win = (res_win / ober_own_win) if (ober_own_win == ober_own_win and ober_own_win > 0) else float("nan")
        live_valid = [c for c in live_cover if c == c]
        tl = getattr(self.executor, "tier_lookups", None) or {}
        tls = float(sum(int(v) for v in tl.values()))
        valid = [c for c in cover if c == c]
        return {
            "D": D, "layers": L, "k_mean": float(K.mean()), "cover": cover, "valid": len(valid),
            "cover_p50": float(np.median(valid)) if valid else float("nan"),
            "cover_min": float(min(valid)) if valid else float("nan"),
            "cover_min_layer": int(np.nanargmin(np.asarray(cover))) if valid else -1,
            "resident_pct": 100.0 * res / total, "obergrenze_pct": 100.0 * ober / total, "lookups": total,
            "win_lookups": wtot,
            "resident_win_pct": (100.0 * float(W[host].sum()) / wtot) if wtot > 0 else float("nan"),
            "ober_win_pct": (100.0 * float(W[top].sum()) / wtot) if wtot > 0 else float("nan"),
            "hit_cum_pct": (100.0 * float(tl.get(HOST_TIER, 0)) / tls) if tls > 0 else float("nan"),
            "cover_live": live_cover, "live_valid": len(live_valid),
            "cover_live_p50": float(np.median(live_valid)) if live_valid else float("nan"),
            "cover_live_min": float(min(live_valid)) if live_valid else float("nan"),
            "ober_own_win_pct": ober_own_win, "rel_win": rel_win,
        }

    def _live_cover(self, host: np.ndarray, K: np.ndarray, L: int, E: int) -> List[float]:
        """Per layer: share of the host residents among the top-K' by ``executor.heat`` (the decayed heat the cascade plans by); nan = no live heat
        (or the executor has none: all nan, the line shows '-')."""
        H = getattr(self.executor, "heat", None)
        if H is None:
            return [float("nan")] * L
        H = np.asarray(H, dtype=np.float64)
        if H.ndim != 2:
            return [float("nan")] * L
        out: List[float] = []
        for l in range(L):
            if l >= H.shape[0]:
                out.append(float("nan"))
                continue
            h = H[l, :E]
            kk = min(int(K[l]), int(np.count_nonzero(h > 0)))
            if kk <= 0:
                out.append(float("nan"))
                continue
            order = np.argsort(-h, kind="stable")[:kk]
            out.append(float(host[l, order].sum()) / kk)
        return out

    def _line(self, job_id: Any) -> Optional[str]:
        m = self.compute()
        if m is None:
            return None     # no decode lookups yet (warm-up / prefill only): quiet
        self._prev = m["D"]
        f = lambda v: "-" if v != v else f"{v:.1f}"  # noqa: E731
        cov = ",".join("-" if c != c else str(int(round(100.0 * c))) for c in m["cover"])
        rw = "-" if m["rel_win"] != m["rel_win"] else f"{m['rel_win']:.2f}"
        line = (f"{MARK} rank={self.rank} job={job_id} jobs={self.jobs_total} moves={self.moves} layers={m['valid']}/{m['layers']} k_mean={m['k_mean']:.1f} "
                f"cover_p50_pct={f(100 * m['cover_p50'])} cover_min_pct={f(100 * m['cover_min'])}@L{m['cover_min_layer']} "
                f"resident_pct={f(m['resident_pct'])} obergrenze_pct={f(m['obergrenze_pct'])} gap_pts={f(m['obergrenze_pct'] - m['resident_pct'])} "
                f"decode_lookups={m['lookups']:.0f} win_lookups={m['win_lookups']:.0f} resident_win_pct={f(m['resident_win_pct'])} "
                f"ober_win_pct={f(m['ober_win_pct'])} hit_cum_pct={f(m['hit_cum_pct'])} "
                f"cover_live_p50_pct={f(100 * m['cover_live_p50'])} cover_live_min_pct={f(100 * m['cover_live_min'])} "
                f"ober_own_win_pct={f(m['ober_own_win_pct'])} rel_win={rw} "
                f"cover_pct={cov} {LEGEND}")
        self.moves = 0
        self.lines += 1
        LAST.clear()
        LAST.update({"cover_live_p50_pct": 100.0 * m["cover_live_p50"], "cover_live_min_pct": 100.0 * m["cover_live_min"], "rel_win": m["rel_win"],
                     "ober_own_win_pct": m["ober_own_win_pct"], "resident_win_pct": m["resident_win_pct"], "jobs": self.jobs_total})
        self.emit(line)
        return line


def arm(driver: Any, recorder: Any = None, *, rank: int = 0) -> Optional[Residency]:
    """Attach the recorder to the cascade driver (``driver._residency``; ``_commit_finish`` calls it). None = off. Never raises."""
    try:
        every = every_from_env()
        if every <= 0:
            logger.info("%s OFF (%s=0)", MARK, ENV)
            return None
        rec = recorder if recorder is not None else getattr(driver, "recorder", None)
        if rec is None or not callable(getattr(rec, "decode_counts", None)):
            logger.info("%s OFF by=no_heat_recorder: no HeatRecorder with decode_counts on this boot", MARK)
            return None
        r = Residency(getattr(driver, "executor", None), rec, every=every, rank=rank)
        driver._residency = r
        logger.info("%s", r.on_line())
        return r
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s not armed: %s: %s", MARK, type(exc).__name__, exc)
        return None
