# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-1110 (Tausch T1, 2.6, 5): the shadow and pending book of the expert swap. A refused
``no_spare`` pair (layer, promote expert) is PREBOOKED instead of being recounted in every plan (plan thread only, no card access, no round path); free homes
of the deeper tier keep shadow copies of the coldest experts of the tier above, and a swap onto a READY shadow is a zero-byte flip. Plain data structures --
no torch, no lock (the plan thread owns both books), readers get copies (``list(d.items())``).

* ``ShadowBook``: shadows per ``(layer, tier)`` as ``{home -> ShadowEntry(expert, state, t)}`` with ``state`` ``"raw"`` or ``"ready"``. One home holds one
  expert; one expert holds one home per ``(layer, tier)`` -- a second home replaces the first and hands the old home back. ``trim(k)`` keeps the ``k``
  youngest entries per ``(layer, tier)`` (ready before raw on equal ``t``) and returns the dropped ones oldest first; ``lookup`` finds READY shadows only
  (a raw one does not count); ``is_shadow_home`` answers for raw AND ready (for ``_spares`` later).
* ``PendingBook``: the prebooked ``(layer, expert, dst_tier)`` triples with ``first_t``, ``last_t`` and the repeat count ``n``. Entries keep insertion
  order, so at ``pending_max()`` entries the oldest is ``next(iter(entries))`` -- O(1) -- and ``pending_dropped`` counts it. ``drain_new(limit)`` hands
  out the pairs newly booked since the last drain, oldest first, exactly once per booking -- through a LAZY ``(key, gen)`` queue (dead tuples are skipped
  at the drain, one compaction bounds it; there is no consumer yet, the drain stands alone here).
* ``coldest_of``: the ``k`` coldest experts of one usage row among the candidates, ascending, ties by ascending expert id (the lexsort rule of
  :func:`formhp_cold_ts.coldest`).
* The executor's ``ShadowState`` (``book_of``, the ``formhp_cold_ts.book_of`` slot pattern): ``book_pending`` books one refused ``no_spare`` pair beside
  the existing refusal counters (those stay exactly as they are), ages it on repeats, and sweeps stale pairs at most every 60 s on the plan thread;
  ``window_line`` speaks the FORMHP-SWAP-SHADOW summary line with the counters and their deltas. Reads on the scheduler thread, writes on the plan
  thread, never raises into a plan or a summary.

Default ON (``FLLIPER_FORMHP_SHADOW=0`` = off, bisect only); ``FLLIPER_FORMHP_SHADOW_K`` caps the shadows per ``(layer, tier)`` (default 8 -- preliminary,
the time series of FORMHP-COLD-TS sets the final value; the main distributor decides the real count at the end, this is the planner's supply bound only),
``FLLIPER_FORMHP_SHADOW_PENDING_MAX`` caps the pending book (default 4096).

Fremdprojekte: nothing to take, rides on formhp_cold_ts / formhp_tier_inv patterns (the books are plain dicts behind ``__slots__``; numpy's lexsort for the
coldest k; EPLB / vLLM / SGLang have no refused-pair prebook or per-(layer, tier) shadow table to take).
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: the two shadow states: a landed-but-unpacked copy is "raw", a usable one is "ready"
STATE_RAW = "raw"
STATE_READY = "ready"


#: the documented OFF words of the shadow switch (everything else that is set means ON; unset = the default ON)
_OFF_WORDS = ("0", "false", "off", "no")

#: formhp-shadow-card-1111 (T1.3): the marker inside the JOB WORD of a FILL job (``CascadeSwapDriver.shadow_fill`` gives its id as
#: ``next_job | FILL_JOB_BIT``; ``next_job`` itself keeps counting plain). EVERY book and header carries the job word as it is -- the
#: mailbox header word, ``PeerSwapData._landed`` / ``_shadow``, ``V100Peer._landed_by`` -- so the bit recognizes a fill's landed copies
#: everywhere: they survive the job purges and the orphan release and stay valid over jobs. Bit 29 leaves the LOW bits intact, which is
#: what the record-kind read ``last_job & 3`` (formhp_control) and the ROWS word ``op | n << 2`` rely on. Job-Id comparisons that count
#: SMALLER-THAN (``commit()``'s purge, the SRCQ leak read) compare against the plain ``next_job`` stamps -- a flagged id is above every
#: plain one and stays, which is exactly the point; where a smaller-than decision must see the REAL order, mask the bit first.
FILL_JOB_BIT = 1 << 29


def is_fill_job(job) -> bool:
    """Does this job word come from a FILL job? The bit answers alone -- never a whole-id comparison (the flagged id is huge by design)."""
    try:
        return bool(int(job) & FILL_JOB_BIT)
    except (TypeError, ValueError):
        return False


def enabled() -> bool:
    """``FLLIPER_FORMHP_SHADOW`` (default ON; ``0/false/off/no`` = off, bisect only). The env layer first (Form B ``EnvBool``, environ.py) like
    :func:`formhp_cold_ts.enabled`, with one fix on top: ``EnvBool`` does not parse ``"off"``, so the documented OFF words are checked against the raw
    variable as well -- an explicitly set switch must answer the same through both paths (an unset variable still goes through the env layer, so a future
    profile default of the field keeps working)."""
    raw = str(os.environ.get("FLLIPER_FORMHP_SHADOW", "") or "").strip().lower()
    if raw:
        return raw not in _OFF_WORDS
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SHADOW.get())
    except Exception:  # noqa: BLE001
        return True


def _env_str(name: str) -> str:
    """The value as a string -- a falsy-but-set 0 stays "0" here (unlike ``str(x or "")``), so ``shadow_k`` can apply its MIN of 1 to an explicit 0."""
    try:
        from flliper.srt.environ import envs

        v = getattr(envs, name).get()
        return "" if v is None else str(v)
    except Exception:  # noqa: BLE001
        return str(os.environ.get(name, "") or "")


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    try:
        v = int(raw) if raw else default
    except ValueError:
        v = default
    return max(1, v)


def shadow_k() -> int:
    """``FLLIPER_FORMHP_SHADOW_K``: at most this many shadows per ``(layer, tier)`` (default 8, min 1)."""
    return _env_int("FLLIPER_FORMHP_SHADOW_K", 8)


def pending_max() -> int:
    """``FLLIPER_FORMHP_SHADOW_PENDING_MAX``: at most this many prebooked ``(layer, expert, dst_tier)`` pairs (default 4096, min 1)."""
    return _env_int("FLLIPER_FORMHP_SHADOW_PENDING_MAX", 4096)


class ShadowEntry:
    """One shadow: the expert it copies, its state (``"raw"`` / ``"ready"``) and the time it was added (``trim`` keeps the youngest)."""

    __slots__ = ("expert", "state", "t")

    def __init__(self, expert: int, state: str, t: float) -> None:
        self.expert = int(expert)
        self.state = state
        self.t = float(t)


class ShadowBook:
    """The shadow table of the plan thread: per ``(layer, tier)`` a mapping ``home -> ShadowEntry``. One home holds at most one expert; one expert holds at
    most one home per ``(layer, tier)``. No lock: the plan thread owns this book; readers take copies."""

    __slots__ = ("tiers",)

    def __init__(self) -> None:
        self.tiers: Dict[Tuple[int, int], Dict[int, ShadowEntry]] = {}

    def _homes(self, layer: int, tier: int) -> Dict[int, ShadowEntry]:
        return self.tiers.setdefault((int(layer), int(tier)), {})

    def add(self, layer: int, tier: int, home: int, expert: int, now: Optional[float] = None) -> Optional[int]:
        """Book ``expert`` into ``home`` as a RAW shadow; returns the home this expert held BEFORE (the replaced one), None when the binding is new. A home
        holds one expert (the new entry replaces whatever sat on it); an expert holds one home per ``(layer, tier)`` (a second home replaces the first and
        its home is returned -- the caller hands it back to the free homes)."""
        homes = self._homes(layer, tier)
        h = int(home)
        e = int(expert)
        t = time.time() if now is None else float(now)
        old: Optional[int] = None
        for held, ent in list(homes.items()):
            if held != h and ent.expert == e:
                del homes[held]
                old = held
        homes[h] = ShadowEntry(e, STATE_RAW, t)
        return old

    def mark_ready(self, layer: int, tier: int, home: int) -> bool:
        """A landed, unpacked shadow becomes usable. True when the home holds a shadow, False when it does not."""
        ent = self._homes(layer, tier).get(int(home))
        if ent is None:
            return False
        ent.state = STATE_READY
        return True

    def drop(self, layer: int, tier: int, home: int) -> Optional[int]:
        """Discard one shadow by home; returns its expert id, None when the home held nothing."""
        homes = self._homes(layer, tier)
        ent = homes.pop(int(home), None)
        return None if ent is None else ent.expert

    def drop_expert(self, layer: int, expert: int) -> int:
        """Discard every shadow of ``expert`` under ``layer`` in ALL tiers (e.g. the expert moved for real); returns how many homes were freed."""
        e = int(expert)
        l = int(layer)
        freed = 0
        for (blayer, _tier), homes in self.tiers.items():
            if blayer != l:
                continue
            for held, ent in list(homes.items()):
                if ent.expert == e:
                    del homes[held]
                    freed += 1
        return freed

    def lookup(self, layer: int, tier: int, expert: int) -> Optional[int]:
        """The READY shadow home of ``expert`` at this ``(layer, tier)``, None when there is none -- a RAW shadow does not count (a flip onto it would
        still pay the unpack). Reads through ``tiers.get``: a reader (the scheduler thread at the summary line) never creates a key."""
        homes = self.tiers.get((int(layer), int(tier)))
        if homes is None:
            return None
        for held, ent in list(homes.items()):
            if ent.expert == int(expert) and ent.state == STATE_READY:
                return held
        return None

    def homes_of(self, layer: int, tier: int) -> Dict[int, int]:
        """A COPY of this ``(layer, tier)``'s table: home -> expert (raw and ready alike). Reads through ``tiers.get`` -- no key is created."""
        homes = self.tiers.get((int(layer), int(tier)))
        return {} if homes is None else {held: ent.expert for held, ent in list(homes.items())}

    def is_shadow_home(self, layer: int, tier: int, home: int) -> bool:
        """Does this home carry a shadow (raw OR ready -- for ``_spares`` later: a raw shadow still occupies its home)? Reads through ``tiers.get``."""
        homes = self.tiers.get((int(layer), int(tier)))
        return homes is not None and int(home) in homes

    def count(self, layer: Optional[int] = None, tier: Optional[int] = None) -> int:
        """How many shadows the book holds; ``layer`` / ``tier`` narrow the count when given. Iterates a snapshot of the outer dict."""
        l = None if layer is None else int(layer)
        t = None if tier is None else int(tier)
        n = 0
        for (blayer, btier), homes in list(self.tiers.items()):
            if (l is None or blayer == l) and (t is None or btier == t):
                n += len(homes)
        return n

    def trim(self, k: int) -> List[Tuple[int, int, int]]:
        """Per ``(layer, tier)`` keep the ``k`` youngest shadows (by add time; READY before RAW on equal time) and return the freed
        ``(layer, tier, home)`` triples, oldest first -- the caller hands those homes back to the distributor."""
        kk = max(1, int(k))
        out: List[Tuple[int, int, int]] = []
        for (layer, tier), homes in self.tiers.items():
            if len(homes) <= kk:
                continue
            order = sorted(homes.items(), key=lambda hv: (-hv[1].t, 0 if hv[1].state == STATE_READY else 1, hv[0]))
            gone = order[kk:]
            gone.sort(key=lambda hv: (hv[1].t, hv[0]))          # returned oldest first
            for held, _ent in gone:
                del homes[held]
            out.extend((layer, tier, held) for held, _ent in gone)
        return out

    def stats(self) -> Dict[str, object]:
        """``total`` / ``ready`` / ``raw`` plus ``per_tier`` counts -- for FORMHP-SWAP-SHADOW (T1.7)."""
        total = ready = 0
        per_tier: Dict[int, int] = {}
        for (_blayer, btier), homes in list(self.tiers.items()):
            if homes:
                per_tier[btier] = per_tier.get(btier, 0) + len(homes)
            total += len(homes)
            ready += sum(1 for ent in homes.values() if ent.state == STATE_READY)
        return {"total": total, "ready": ready, "raw": total - ready, "per_tier": per_tier}


def coldest_of(usage_row: np.ndarray, candidates: Iterable[int], k: int) -> List[int]:
    """The ``k`` experts of ``candidates`` with the SMALLEST ``usage_row[e]`` (ascending; ties by ascending expert id -- the lexsort rule of
    :func:`formhp_cold_ts.coldest`; fewer candidates than ``k``: all of them; empty candidates: []). ``usage_row`` is one ``[E]`` row of the heat
    snapshot. One numpy pass, no Python loop over experts."""
    idx = np.asarray(list(candidates), dtype=np.int64)
    if idx.size == 0:
        return []
    u = np.asarray(usage_row, dtype=np.float64)
    kk = max(1, int(k))
    # primary: usage ascending; tie-break: expert id ascending (lexsort: the LAST key is primary)
    order = np.lexsort((idx, u[idx]))
    return [int(e) for e in idx[order[:kk]]]


class PendingEntry:
    """One prebooked pair: when it was first and last seen, how often (``n``) and its GENERATION (``new_total`` at creation -- unique per booking, the
    lazy queue matches its tuples against it)."""

    __slots__ = ("first_t", "last_t", "n", "gen")

    def __init__(self, first_t: float, last_t: float, n: int, gen: int) -> None:
        self.first_t = float(first_t)
        self.last_t = float(last_t)
        self.n = int(n)
        self.gen = int(gen)


class PendingBook:
    """The prebook ``(layer, expert, dst_tier)`` pairs of the plan thread: a refused ``no_spare`` pair is booked once and stays, instead of being counted
    up again in every plan. At ``pending_max()`` pairs the oldest falls out (``pending_dropped`` counts it): entries keep insertion order (a repeat
    booking never reorders them), so the oldest is ``next(iter(entries))`` -- O(1), no min-scan. Repeat bookings only age the pair (``n += 1``,
    ``last_t``). The ``drain_new`` queue is LAZY: it holds ``(key, gen)`` tuples and nothing removes from it per drop/expire/discard -- ``drain_new``
    skips a tuple whose key is gone or whose generation no longer matches the live entry (a pair booked again after falling out carries a new
    generation, its old tuple is dead), and one pair thus comes exactly once per booking. The queue stays bounded: above ``4 * cap`` tuples a
    single O(n) compaction keeps the live ones. The bound ``cap`` is read from ``pending_max()`` ONCE at construction (the env read per booking would
    outcost the booking itself; a change of the variable takes effect on the next book built). No lock: plan thread only."""

    __slots__ = ("entries", "queue", "cap", "new_total", "repeat_total", "dropped")

    def __init__(self) -> None:
        self.entries: Dict[Tuple[int, int, int], PendingEntry] = {}     # insertion order == first_t order (repeats keep their slot)
        self.queue: deque = deque()                                     # (key, gen) tuples booked since the last drain_new, oldest first
        self.cap = pending_max()                                        # read once: env reads per booking would outcost the booking
        self.new_total = 0
        self.repeat_total = 0
        self.dropped = 0

    @property
    def pending_dropped(self) -> int:
        """Alias of ``dropped`` under the name the environ comment and the summary line use."""
        return self.dropped

    @staticmethod
    def _key(layer: int, expert: int, dst_tier: int) -> Tuple[int, int, int]:
        return (int(layer), int(expert), int(dst_tier))

    def add(self, layer: int, expert: int, dst_tier: int, now: Optional[float] = None) -> bool:
        """Book the pair. True = newly booked (its ``(key, gen)`` tuple enters the ``drain_new`` window), False = repeat (``n += 1``, ``last_t = now``,
        position kept). When the book is at ``pending_max()``, the oldest pair falls out first."""
        t = time.time() if now is None else float(now)
        key = self._key(layer, expert, dst_tier)
        ent = self.entries.get(key)
        if ent is not None:
            ent.n += 1
            ent.last_t = t
            self.repeat_total += 1
            return False
        while len(self.entries) >= self.cap:
            oldest = next(iter(self.entries))       # insertion order == first_t order: O(1), no scan
            del self.entries[oldest]                # its queue tuple dies lazily at the drain (generation check), no per-key removal here
            self.dropped += 1
        self.new_total += 1
        self.entries[key] = PendingEntry(t, t, 1, self.new_total)
        self.queue.append((key, self.new_total))
        if len(self.queue) > 4 * self.cap:          # bound the lazy queue: one O(n) sweep keeps the live tuples
            self.queue = deque((k, g) for k, g in self.queue
                               if (e := self.entries.get(k)) is not None and e.gen == g)
        return True

    def contains(self, layer: int, expert: int, dst_tier: int) -> bool:
        """Is this pair currently prebooked?"""
        return self._key(layer, expert, dst_tier) in self.entries

    def discard(self, layer: int, expert: int, dst_tier: int) -> bool:
        """Take the pair out (e.g. it got a home by other means); True when it was booked. Its queued tuple goes dead with it (the drain skips it)."""
        return self.entries.pop(self._key(layer, expert, dst_tier), None) is not None

    def expire(self, older_than_s: float, now: Optional[float] = None) -> int:
        """Drop every pair whose LAST sighting is older than ``now - older_than_s`` (a repeat booking keeps a pair alive); returns how many fell out.
        One pass over the entries; the queue needs no per-key work (lazy)."""
        t = time.time() if now is None else float(now)
        cutoff = t - float(older_than_s)
        gone = [k for k, ent in list(self.entries.items()) if ent.last_t < cutoff]
        for k in gone:
            del self.entries[k]
        return len(gone)

    def drain_new(self, limit: int) -> List[Tuple[int, int, int]]:
        """The pairs NEWLY booked since the last drain, oldest first, at most ``limit`` -- the fill demands (S5 consumes them; each pair comes exactly
        once, repeats ride on the first booking). A queued tuple is returned only while its key lives with the SAME generation: pairs dropped, expired
        or discarded in between -- and their older incarnations -- are skipped."""
        lim = max(0, int(limit))
        out: List[Tuple[int, int, int]] = []
        while self.queue and len(out) < lim:
            key, gen = self.queue.popleft()
            ent = self.entries.get(key)
            if ent is not None and ent.gen == gen:
                out.append(key)
        return out

    def distinct(self) -> int:
        """How many distinct pairs are prebooked."""
        return len(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


class ShadowState:
    """The executor's pair of books (plan thread): the shadow table, the pending book, the last expire stamp, the counter snapshot of the last
    FORMHP-SWAP-SHADOW line (``prev`` = ``(new, repeat, dropped, fills, fill_moves, flips, flip_moves)``) and the per-state ON flag.
    ``fills_done`` / ``fill_moves`` count the FINISHED fill jobs (S5a), ``flips_done`` / ``flip_moves`` the FINISHED shadow-flip jobs
    (T1.4 -- the COMMIT that flipped onto a ready shadow) -- no swap counter touches them. Plain attrs, no lock -- the plan thread owns it."""

    __slots__ = ("shadow", "pending", "last_expire", "prev", "said", "fills_done", "fill_moves", "flips_done", "flip_moves", "fe_prev")

    def __init__(self) -> None:
        self.shadow = ShadowBook()
        self.pending = PendingBook()
        self.last_expire = 0.0
        self.prev = (0, 0, 0, 0, 0, 0, 0)
        self.said = False
        self.fills_done = 0
        self.fill_moves = 0
        self.flips_done = 0
        self.flip_moves = 0
        #: formhp-shadow-fe-1111 (T1.7): the cumulative values the FEATURE-EFFECT ``swap-shadow`` saw at its last window (same pattern as
        #: ``TierInv.fe_prev``): the window counts DELTAS, never double.
        self.fe_prev: Dict[str, int] = {}


#: the ON line is said once per process (same module-level guard as ``formhp_cold_ts._SAID``)
_SAID = {"on": False}


def say_on() -> None:
    """The ON line, once per process."""
    if _SAID["on"]:
        return
    _SAID["on"] = True
    logger.info("FORMHP-SHADOW on: refused no_spare pairs (layer, promote expert, destination tier) are prebooked once per pair instead of counted afresh "
                "in every plan; the existing refusal counters are unchanged; shadows (S3 ff.) and fills (S5) follow; FLLIPER_FORMHP_SHADOW / _K / _PENDING_MAX")


def book_of(ex: Any) -> ShadowState:
    """The executor's shadow state (created on first use; the same ``__dict__`` slot pattern as :func:`formhp_cold_ts.book_of`)."""
    d = getattr(ex, "__dict__", None)
    st = d.get("_shadow_state") if d is not None else None
    if st is None:
        st = ShadowState()
        if d is not None:
            d["_shadow_state"] = st
    return st


def book_pending(ex: Any, layer: int, expert: int, dst_tier: int, why: Optional[str], now: Optional[float] = None) -> None:
    """One refused pair at the take loop: ONLY ``why == "no_spare"`` is prebooked -- the pair (layer, promote expert, destination tier) enters the
    pending book once, every further refusal of the SAME pair only raises its repeat count. The existing refusal counters (``gated["mailbox"]``,
    ``skips["no_spare"]``, tier-inv refused, cold-ts sets) stay exactly as they are -- this books beside them and changes no planning decision. The plan
    thread calls it (the take loop); at most every 60 s it also expires stale pairs (600 s without a sighting) on the same thread, so the pending book
    is touched by the plan thread only. Never raises."""
    if why != "no_spare" or not enabled():
        return
    try:
        st = book_of(ex)
        if not st.said:
            st.said = True
            say_on()
        t = time.time() if now is None else float(now)
        if t - st.last_expire >= 60.0:            # the stale-pair sweep rides on the same thread as the bookings
            st.last_expire = t
            st.pending.expire(600.0, t)
        st.pending.add(int(layer), int(expert), int(dst_tier), t)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FORMHP-SHADOW pending booking failed: %s", exc)


def window_line(ex: Any, dt: float, skipped: Optional[Mapping[str, int]] = None) -> None:
    """The FORMHP-SWAP-SHADOW window line, next to the tier-inv FEATURE-EFFECT at the summary: pending pairs (distinct) and the cumulative counters with
    their deltas since the last line, the shadow book's fill (shadows/ready), the finished fill jobs (``fills`` with its delta, ``fill_moves``
    cumulative -- S5a) and the named refusals of ``CascadeSwapDriver.shadow_fill`` (from the driver's ``skips``, the ``shadow_refused_*`` entries).
    Reads counters and ``len`` only (the line runs on the scheduler thread while the plan thread owns the books; ``ShadowBook.stats`` walks the bounded
    per-(layer, tier) keys, nothing over experts); logs NOTHING when the switch is off; never raises. The flip jobs of T1.4 ride behind the refused
    list as ``flips=n(+d) flip_moves=m``."""
    if not enabled():
        return
    try:
        st = book_of(ex)
        p = st.pending
        new, rep, dropped = int(p.new_total), int(p.repeat_total), int(p.dropped)
        fills, fmv = int(st.fills_done), int(st.fill_moves)
        flips, flv = int(st.flips_done), int(st.flip_moves)
        pn, pr, pd, pf, pv, pfl, pfv = (tuple(st.prev) + (0, 0, 0, 0, 0))[:7]   # a 5-field prev of an older boot reads with zero tails
        st.prev = (new, rep, dropped, fills, fmv, flips, flv)
        stats = st.shadow.stats()
        extra = ""
        if skipped:
            parts = [f"{str(k)[len('shadow_refused_'):]}:{int(v)}" for k, v in sorted(skipped.items())
                     if str(k).startswith("shadow_refused_") and int(v)]
            extra = (" refused=" + ",".join(parts)) if parts else ""
        logger.info("FORMHP-SWAP-SHADOW window_s=%.0f pending=%d new=%d(+%d) repeat=%d(+%d) dropped=%d(+%d) shadows=%d ready=%d fills=%d(+%d) fill_moves=%d%s flips=%d(+%d) flip_moves=%d",
                    float(dt), p.distinct(), new, new - pn, rep, rep - pr, dropped, dropped - pd,
                    int(stats["total"]), int(stats["ready"]), fills, fills - pf, fmv, extra, flips, flips - pfl, flv)
    except Exception as exc:  # noqa: BLE001 -- an instrument never fails the summary
        logger.debug("FORMHP-SWAP-SHADOW line failed: %s", exc)


#: FEATURE-EFFECT name of the shadow book (formhp-shadow-fe-1111 T1.7)
FE_NAME = "swap-shadow"


def _konto_mib_sum() -> float:
    """The shadow accounts of ALL cards summed (``formhp_vram_haus.BOSS.shadow_mib`` over the cards in the Hauptverteiler's book); without
    the module loaded: 0.0 -- the reading then simply says what it can see."""
    try:
        import sys as _sys  # noqa: PLC0415

        vh = _sys.modules.get("flliper.srt.formhp_vram_haus")
        boss = getattr(vh, "BOSS", None) if vh is not None else None
        if boss is None:
            return 0.0
        return float(sum(boss.shadow_mib(c) for c in sorted(getattr(boss, "_shadow", {}))))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0.0


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """An INSTRUMENT reading (verdict INFO, like ``tier-inversions``): the window's fill/flip jobs, their moves, the owed discards and the
    launch drops, plus ``treffer_pct`` -- the share of the refused ``no_spare`` pairs of the take loop that a shadow already answered without
    a copy. The no_spare figure rides in through ``skips['no_spare']`` (the counter the cascade's take loop already keeps; named source)."""
    c = f.counters
    fills, fmv = int(c.get("fills", 0)), int(c.get("fill_moves", 0))
    flips, flv = int(c.get("flips", 0)), int(c.get("flip_moves", 0))
    ns = int(c.get("no_spare", 0))
    if flv + ns > 0:                                    # NO denominator: named 'treffer n/a', never a division by zero
        treffer = "treffer_pct=%.0f%%" % (100.0 * flv / (flv + ns))
    else:
        treffer = "treffer n/a"
    ex = [f"fills={fills}", f"fill_moves={fmv}", f"flips={flips}", f"flip_moves={flv}",
          f"dropped_at_launch={int(c.get('shadow_dropped_at_launch', 0))}", f"discard_owed={int(c.get('shadow_discard_owed', 0))}",
          f"refused={int(c.get('_refused_sum', 0))}", treffer]
    why = ("instrument: fill/flip jobs of the shadow book and their moves over the summary window, the named refusals (refused / flip_refused per grund), "
           "the owed V100 discards and the launch-side shadow drops; treffer_pct = flip_moves / (flip_moves + no_spare refusals of the window) -- "
           "the share of refused pairs a ready shadow answered without a copy")
    return "INFO", why, " ".join(ex)


def register_fe(fe: Any) -> None:
    """The FEATURE-EFFECT hypothesis of the shadow book: main quantity ``flip_moves`` (every flip is one COMMIT record, one RUN pause --
    ``higher_is_better``), the assumption of T0.1 in ``physics_src``, re-set from the time series once it stands."""
    fe.register(FE_NAME, "flip_moves", 0.0, None, cost="dict reads per summary window on the scheduler thread", lower_is_better=False,
                verdict_fn=_verdict, main_key="flip_moves", physics_src="Annahme: über 80 %, nach der Zeitreihe aus T0.1 neu setzen")


def window_effect(ex: Any, dt: float, skipped: Optional[Mapping[str, int]] = None) -> None:
    """The FEATURE-EFFECT ``swap-shadow`` at the SAME summary tick that speaks ``window_line`` (no timer of its own): the window counts
    DELTAS against ``ShadowState.fe_prev`` -- fills / fill_moves / flips / flip_moves, ``shadow_dropped_at_launch``, ``shadow_discard_owed``,
    every ``shadow_refused_<grund>`` as ``refused:<grund>`` and every ``shadow_flip_refused_<grund>`` as ``flip_refused:<grund>``, the pending
    book's new / repeat / dropped and the take loop's ``no_spare`` -- plus the observed shadows / ready / konto_mib of the window. Silent when
    the shadow switch is off; never raises into the summary."""
    if not enabled():
        return
    try:
        from flliper.srt import feature_effect as fe  # noqa: PLC0415 -- local import: no import ring with the heavy package init

        register_fe(fe)
        fe.set_active(FE_NAME, 1)
        st = book_of(ex)
        cur: Dict[str, int] = {"fills": int(st.fills_done), "fill_moves": int(st.fill_moves),
                               "flips": int(st.flips_done), "flip_moves": int(st.flip_moves),
                               "new": int(st.pending.new_total), "repeat": int(st.pending.repeat_total), "dropped": int(st.pending.dropped)}
        rsum = 0
        for k, v in (skipped or {}).items():
            ks = str(k)
            if ks.startswith("shadow_flip_refused_"):
                cur[f"flip_refused:{ks[len('shadow_flip_refused_'):]}"] = int(v)
                rsum += int(v)
            elif ks.startswith("shadow_refused_"):
                cur[f"refused:{ks[len('shadow_refused_'):]}"] = int(v)
                rsum += int(v)
            elif ks in ("shadow_dropped_at_launch", "shadow_discard_owed", "no_spare"):
                cur[ks] = int(v)
        cur["_refused_sum"] = rsum
        prev, st.fe_prev = st.fe_prev, dict(cur)
        for k, v in cur.items():
            d = v - int(prev.get(k, 0))
            if d:
                fe.count(FE_NAME, k, float(d))
        fe.count(FE_NAME, "window_s", float(dt))
        stats = st.shadow.stats()
        fe.observe(FE_NAME, float(stats["total"]), "shadows")
        fe.observe(FE_NAME, float(stats["ready"]), "ready")
        fe.observe(FE_NAME, float(_konto_mib_sum()), "konto_mib")
        fe.observe(FE_NAME, float(st.flip_moves), "flip_moves")        # the head metric of the line rides the same observation style as tier-inv
    except Exception as exc:  # noqa: BLE001 -- an instrument never fails the summary
        logger.debug("FEATURE-EFFECT %s failed: %s", FE_NAME, exc)
