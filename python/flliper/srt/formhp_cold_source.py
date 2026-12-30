# SPDX-License-Identifier: Apache-2.0
"""FORMHP-COLD-SOURCE: the cold lookups of the decode rounds BY THE SOURCE of the CPU row they hit (formhp-roundclock-1107 (D)).

Why. FORMHP-ROUND counts the unique cold experts per layer (230v5k bs6: cold_mean ~94 per layer, COLD_KILL) but not WHY an expert is on
the CPU tier. With an EMPTY CPU tier (5 cards, cpu_tier=empty) every cold row is one of three kinds the host put there itself:

* ``lent``    -- a LEND VICTIM: a host expert the chunk room lent (``HostKvElastic.lent``, demoted into a RESERVE row for a prefill's room,
  brought back by the hand-back);
* ``reserve`` -- any other expert on a RESERVE row (``_reserve`` row objects of ``append_reserve_rows``: KV-stage grow demotions, cascade
  demotions into free reserve rows) -- not lent now;
* ``cpu``     -- an expert on an ordinary CPU-tier row (the placement's CPU experts, a boot with a CPU rest);
* ``copy``    -- an S5e PREFILL COPY row (``boot.prefill_copy_rows``, the cascade's pinned rows): the decode map never names one, so a
  non-zero count here is a map defect, not a placement fact;
* ``unknown`` -- a row index outside the layer's arena (never expected; counted, not raised).

Line (one per ``per_line`` sampled decode rounds; sampled = every ``FLLIPER_FORMHP_COLD_SOURCE``-th drained round, default 16)::

    FORMHP-COLD-SOURCE rank=0 samples=<n> every=<k> cold_uniq=<p50>/<p90> lent_uniq=.. reserve_uniq=.. cpu_uniq=.. copy_uniq=.. unknown_uniq=..
        cold_lk=<p50>/<p90> lent_lk=.. reserve_lk=.. cpu_lk=.. copy_lk=.. lent_share=<lent_uniq / cold_uniq over the window> (legend)

``*_uniq`` = distinct cold experts of that source per round (summed over the layers -- the same unit as FORMHP-ROUND ``cold_total``),
``*_lk`` = their routed lookups per round (the AVX2 work). FEATURE-EFFECT ``cold-source``: metric = ``lent_uniq`` per round (the price of
the chunk room's lend in the decode -- target 0: a lent expert is a prefill's loan, not a decode placement), extra keys per source.

Cost (review 817a1eca3, measured on the build machine, L=48 E=512 R=256, 80 cold / 20 lent per layer; the first per-layer form cost 2.6 ms warm):
the round path (the observer's ``counts_all``) only copies the three ``[L, E]`` arrays on a sampled round (~30 us, every 16th round) into a
bounded mailbox; the FEATURE-EFFECT side thread classifies them -- one vectorised gather + two ``bincount``: ~0.17 ms warm, ~0.45 ms on a
sample whose lend set changed (the ``[L, E]`` lend mask is rebuilt only then), ~1.6 ms when the row-kind table is (re)built (the first
sample, a row list that is another object or grew). No device access, no lock; without the side thread (tests) inline.

Fremdprojekte: none adopted -- in-tree inputs only (the cascade mirror's tier_of / cpu_row, the KV elastic's lent set and row objects).
"""

from __future__ import annotations

import logging
import os
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402,F401 -- the tier code is the placement's (einecode S2 C8)

logger = logging.getLogger(__name__)

MARK = "FORMHP-COLD-SOURCE"
ENV = "FLLIPER_FORMHP_COLD_SOURCE"
SOURCES = ("lent", "reserve", "cpu", "copy", "unknown")
#: samples waiting for the side thread (newer ones push older ones out: a stalled side thread costs samples, never memory)
QUEUE_MAX = 8


def _side_alive() -> bool:
    try:
        from flliper.srt import feature_effect as _fe

        return bool(_fe.side_alive())
    except Exception:  # noqa: BLE001 -- no feature_effect: inline
        return False


#: class codes = the index in SOURCES
C_LENT, C_RESERVE, C_CPU, C_COPY, C_UNKNOWN = 0, 1, 2, 3, 4


def every_from_env(default: int = 16) -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_COLD_SOURCE.get()))
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test)
        raw = os.environ.get(ENV, "")
        try:
            return max(0, int(raw)) if raw.strip() else int(default)
        except ValueError:
            return int(default)


def _pq(xs: Sequence[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return s[len(s) // 2] if q <= 0.5 else s[min(len(s) - 1, int(q * len(s) + 0.999999) - 1)]


class ColdSource:
    """``rows_of(l)`` -> the CPU arena's row objects of layer ``l`` (``_reserve`` marks a RESERVE row); ``copy_rows()`` -> {layer: rows of the
    S5e prefill copies}; ``lent()`` -> {layer: {expert: row}} of the chunk room's lend victims now.

    review 817a1eca3 (2,60 ms warm per sampled round in the per-layer form): ONE vectorised pass over the cold cells -- a padded ``[L, R]``
    int8 table of the row kinds (rebuilt per layer only when that layer's row list is another OBJECT or grew -- the ``_pin_cache`` rule --
    or the copy mapping is another object), an ``[L, E]`` bool mask of the lend victims (rebuilt only when the lent dict is another object
    or its per-layer counts changed: ``HostKvElastic.lent`` only grows by ``setdefault(l, {})[e] = r`` and is REPLACED by ``{}`` at a
    hand-back), one gather + two ``bincount``."""

    def __init__(self, *, rows_of: Callable[[int], Any], copy_rows: Callable[[], Dict[int, Any]], lent: Callable[[], Dict[int, Any]],
                 every: int = 16, per_line: int = 64, rank: int = 0, emit: Optional[Callable[[str], None]] = None) -> None:
        self.rows_of, self.copy_rows, self.lent = rows_of, copy_rows, lent
        self.every, self.per_line, self.rank = max(1, int(every)), max(1, int(per_line)), int(rank)
        self.emit = emit if emit is not None else logger.info
        self._calls = 0
        self._codes: Optional[np.ndarray] = None   # [L, R] int8: class code of a row (C_RESERVE / C_CPU / C_COPY), C_UNKNOWN padded
        self._row_key: List[Any] = []              # per layer: (row list object, its length)
        self._copy_src: Any = None                 # the copy mapping object the table was built from
        self._lent_mask: Optional[np.ndarray] = None
        self._lent_key: Any = None                 # (lent dict object, per-layer counts)
        self.rebuilds = {"rows": 0, "lent": 0}
        #: review 817a1eca3: the classification runs on the FEATURE-EFFECT side thread (``side`` False = inline, tests)
        self.side = True
        self._q: Deque[Any] = deque(maxlen=QUEUE_MAX)
        self._collector = False
        self.skipped = 0
        self._u: Dict[str, List[float]] = {k: [] for k in SOURCES + ("cold",)}
        self._k: Dict[str, List[float]] = {k: [] for k in SOURCES + ("cold",)}
        self.lines = 0

    def on_line(self) -> str:
        return (f"{MARK} ON: every {self.every}th drained decode round, the cold experts (tier CPU in the cascade mirror, routed > 0) by the "
                f"source of their CPU row -- lent (chunk room lend victims) / reserve (other RESERVE rows) / cpu (ordinary CPU rows) / copy (S5e "
                f"prefill copies, expected 0 in decode); one line per {self.per_line} samples; FEATURE-EFFECT cold-source metric=lent_uniq "
                f"per round, target 0; the round path snapshots, the FEATURE-EFFECT side thread classifies ({ENV}=0 = off)")

    def _layer_codes(self, l: int, rows: Any, cp: Any) -> np.ndarray:
        n = len(rows) if rows is not None else 0
        k = np.full(n, C_CPU, np.int8)
        for r in range(n):
            if getattr(rows[r], "_reserve", False):
                k[r] = C_RESERVE
        for r in cp or ():
            if 0 <= int(r) < n:
                k[int(r)] = C_COPY
        return k

    def _table(self, L: int) -> np.ndarray:
        """The ``[L, R]`` class-code table; a layer is re-read only when its row list is another object or its length changed, all layers
        when the copy mapping is another object."""
        copies = self.copy_rows() or {}
        full = copies is not self._copy_src or self._codes is None or len(self._row_key) != L
        if full:
            self._copy_src = copies
            self._row_key = [None] * L
        rows_now = [self.rows_of(l) for l in range(L)]
        stale = [l for l in range(L) if self._row_key[l] is None or self._row_key[l][0] is not rows_now[l]
                 or self._row_key[l][1] != (len(rows_now[l]) if rows_now[l] is not None else 0)]
        if not stale:
            return self._codes
        self.rebuilds["rows"] += 1
        R = max([len(r) for r in rows_now if r is not None] + [1])
        if self._codes is None or self._codes.shape[0] != L or self._codes.shape[1] < R:
            old = self._codes
            self._codes = np.full((L, R), C_UNKNOWN, np.int8)
            if old is not None and old.shape[0] == L and not full:
                self._codes[:, : old.shape[1]] = old
        for l in stale:
            k = self._layer_codes(l, rows_now[l], copies.get(l))
            self._codes[l, :] = C_UNKNOWN
            self._codes[l, : len(k)] = k
            self._row_key[l] = (rows_now[l], len(k))
        return self._codes

    def _lent_now(self, L: int, E: int) -> np.ndarray:
        lent = self.lent() or {}
        key = tuple((int(l), len(d)) for l, d in lent.items())
        if self._lent_mask is not None and self._lent_mask.shape == (L, E) and self._lent_key is not None \
                and self._lent_key[0] is lent and self._lent_key[1] == key:
            return self._lent_mask
        self.rebuilds["lent"] += 1
        m = np.zeros((L, E), bool)
        n = sum(c for _l, c in key)
        if n:  # one pass over every (layer, expert) pair, one fancy store (a per-layer loop cost ~0.6 ms at 48 x 20)
            ls = np.fromiter((int(l) for l, d in lent.items() for _e in d), np.int64, n)
            es = np.fromiter((int(e) for d in lent.values() for e in d), np.int64, n)
            ok = (ls >= 0) & (ls < L) & (es >= 0) & (es < E)
            m[ls[ok], es[ok]] = True
        self._lent_mask, self._lent_key = m, (lent, key)
        return m

    def classify(self, heat: np.ndarray, tier_of: Any, cpu_row: Any) -> Dict[str, Dict[str, int]]:
        """One round: {source: {'uniq': n, 'lk': lookups}} over every layer (pure apart from the three readers)."""
        h = np.asarray(heat)
        t = np.asarray(tier_of)
        cr = np.asarray(cpu_row)
        L = min(h.shape[0], t.shape[0], cr.shape[0])
        E = min(h.shape[1], t.shape[1], cr.shape[1])
        h, t, cr = h[:L, :E], t[:L, :E], cr[:L, :E]
        codes = self._table(L)
        lent = self._lent_now(L, E)
        idx = np.flatnonzero((h > 0) & (t == TIER_CPU))
        lay = idx // E
        rows = cr.reshape(-1)[idx].astype(np.int64)
        ok = (rows >= 0) & (rows < codes.shape[1])
        cls = np.full(idx.shape[0], C_UNKNOWN, np.int8)
        cls[ok] = codes[lay[ok], rows[ok]]
        cls[lent.reshape(-1)[idx] & (cls != C_UNKNOWN)] = C_LENT
        ci = cls.astype(np.int64)
        uniq = np.bincount(ci, minlength=len(SOURCES))
        lk = np.bincount(ci, weights=h.reshape(-1)[idx].astype(np.float64), minlength=len(SOURCES))
        return {name: {"uniq": int(uniq[i]), "lk": int(round(lk[i]))} for i, name in enumerate(SOURCES)}

    def on_rows(self, heat: np.ndarray, tier_of: Any, cpu_row: Any) -> Optional[str]:
        """The observer's drain (every decode round, the round path): on every ``every``-th round. With the FEATURE-EFFECT side thread
        alive (production) the round path only SNAPSHOTS the three [L, E] arrays (~30 us: the cascade mirror is edited in place at a
        commit) into a bounded mailbox and the side thread classifies them (:meth:`drain`, a FEATURE-EFFECT collector) -- the warm pass
        is ~0.17 ms, a sample that rebuilds the lend mask ~0.45 ms and the first sample (row kinds) ~1.6 ms (build machine, L=48 E=512),
        so the round rule <= 0.5 ms holds only off the round path. Without the side thread (tests, FLLIPER_FEATURE_EFFECT_SIDE=0):
        inline, as named in the ON line."""
        self._calls += 1
        if self._calls % self.every:
            return None
        if self.side and _side_alive():
            try:
                self._q.append((np.array(heat, copy=True), np.array(tier_of, copy=True), np.array(cpu_row, copy=True)))
                if not self._collector:
                    from flliper.srt import feature_effect as _fe

                    _fe.add_collector(self.drain)
                    self._collector = True
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("%s snapshot failed: %s", MARK, exc)
            return None
        return self._take(heat, tier_of, cpu_row)

    def drain(self) -> None:
        """The side thread's collector: classify every queued sample (the mailbox keeps the newest ``QUEUE_MAX``; older ones dropped)."""
        while True:
            try:
                h, t, c = self._q.popleft()
            except IndexError:
                return
            self._take(h, t, c)

    def _take(self, heat: Any, tier_of: Any, cpu_row: Any) -> Optional[str]:
        try:
            got = self.classify(heat, tier_of, cpu_row)
        except Exception as exc:  # noqa: BLE001 -- an instrument (a lent dict changed size under the side thread: this sample skipped)
            self.skipped += 1
            logger.debug("%s classify failed: %s", MARK, exc)
            return None
        for k in SOURCES:
            self._u[k].append(float(got[k]["uniq"]))
            self._k[k].append(float(got[k]["lk"]))
        self._u["cold"].append(float(sum(got[k]["uniq"] for k in SOURCES)))
        self._k["cold"].append(float(sum(got[k]["lk"] for k in SOURCES)))
        if len(self._u["cold"]) < self.per_line:
            return None
        return self.flush()

    def flush(self) -> Optional[str]:
        n = len(self._u["cold"])
        if not n:
            return None
        f = lambda xs: "-" if not xs else "%.1f/%.1f" % (_pq(xs, 0.5), _pq(xs, 0.9))  # noqa: E731
        tot = sum(self._u["cold"])
        share = (sum(self._u["lent"]) / tot) if tot else 0.0
        line = (f"{MARK} rank={self.rank} samples={n} every={self.every} "
                + " ".join(f"{k}_uniq={f(self._u[k])}" for k in ("cold",) + SOURCES) + " "
                + " ".join(f"{k}_lk={f(self._k[k])}" for k in ("cold",) + SOURCES)
                + f" lent_share={share:.3f} (p50/p90 per sampled decode round, summed over the layers; uniq = distinct cold experts (the "
                "FORMHP-ROUND cold_total unit), lk = their routed lookups; lent = chunk-room lend victims now, reserve = other experts on "
                "RESERVE rows (KV-stage / cascade demotions), cpu = ordinary CPU-tier rows, copy = S5e prefill copy rows (0 expected in "
                "decode), unknown = a row outside the arena)")
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register("cold-source", "lent_uniq", 0.0, 0.0, lower_is_better=True,
                         cost="round path: 3 x [L, E] snapshot (~30 us) every %d rounds; side thread: ~0.17 ms warm classify "
                              "(0.45 ms on a lend change, 1.6 ms first sample)" % self.every,
                         physics_src="a_lend_victim_is_a_prefill_loan_not_a_decode_placement")
            _fe.set_active("cold-source", 1)
            for v in self._u["lent"]:
                _fe.observe("cold-source", v)
            for k in ("reserve", "cpu", "copy"):
                for v in self._u[k]:
                    _fe.observe("cold-source", v, key=f"{k}_uniq")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        for d in (self._u, self._k):
            for k in d:
                d[k] = []
        self.lines += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line


def from_kv(kv: Any, *, rank: int = 0) -> Optional[ColdSource]:
    """The instrument over a ``HostKvElastic`` (its store's CPU rows, its pinned copy rows, its lent set), or None when the switch is 0."""
    every = every_from_env()
    if every <= 0:
        return None

    def rows_of(l: int) -> Any:
        fn = getattr(kv, "_cpu_rows", None)
        return fn(int(l)) if callable(fn) else None

    def copy_rows() -> Dict[int, Any]:
        fn = getattr(kv, "_pinned_rows", None)
        return fn() if callable(fn) else {}

    return ColdSource(rows_of=rows_of, copy_rows=copy_rows, lent=lambda: getattr(kv, "lent", None) or {}, every=every, rank=rank)
