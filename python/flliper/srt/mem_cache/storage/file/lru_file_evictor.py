# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""LRU/size-based file eviction for the HiCache file storage backend.

``HiCacheFile`` is a thin raw-bytes store: it suffixes keys, reads/writes
``.bin`` pages, and answers existence queries. Everything that bounds how much
disk those pages consume -- the LRU recency index, per-file size accounting,
free-space probing, scanning pre-existing files on startup, and unlinking
victims -- lives here so the backend stays a plain key/value store.

A backend constructs one evictor and drives it through a small lifecycle::

    touch(key, path)                 # read hit / already-on-disk: bump recency
    reserve(key, n_bytes) -> bool    # admit a new write, evicting if needed
        commit(key)                  #   write landed on disk
        abort(key)                   #   write failed; release the reservation
    clear()                          # backend wiped all files

When eviction is not configured the evictor is inert: ``reserve`` always admits
and the other calls are no-ops, so the backend behaves as unbounded storage.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple

from flliper.srt import formhp_l3d_pot as _l3_pot
from flliper.srt.mem_cache import l3_key_rule as _l3_rule
from flliper.srt.mem_cache import l3_pass_first as _pass_first
from flliper.srt.mem_cache.storage.file import store_journal as _sj

from flliper.srt.environ import envs
from flliper.srt.mem_cache.pdflip_store_gates import (
    check_index_coverage,
    check_store_cap_fundable,
)
from flliper.srt.utils.common import human_readable_int

logger = logging.getLogger(__name__)

#: the clock a file's time is taken from (linux/time.h; the ``time`` module has no name for it)
CLOCK_REALTIME_COARSE = 5
# How often the free-space watchdog may probe statvfs, in seconds.
_FREE_SPACE_PROBE_INTERVAL_S = 5.0
# Free space must climb this far above min_free before a latched write stop is
# released, so the backend cannot oscillate between stopped and writing.
_FREE_SPACE_RECOVERY_FACTOR = 1.05

# What ``index_coverage`` reports before any scan has run (an inert evictor).
_EMPTY_CENSUS = {
    "indexed_bytes": 0,
    "seen_bytes": 0,
    "indexed_entries": 0,
    "seen_entries": 0,
    "fraction": 1.0,
    # the directory bytes this index does not cover. A measurement of
    # the directory, always reported; whether the cap is ENFORCED against it
    # is a separate question (``_enforced_foreign_bytes``).
    "foreign_bytes": 0,
    # round 2: bytes that ARE in this index (they carry a suffix this
    # group scans) but were written by the sibling GROUP, so this owner counts
    # Them against the cap and must never unlink them. Under the
    # canonical page the two groups' suffix sets INTERSECT, so this is the
    # large term on a Weg-2 store, not a residue.
    "foreign_indexed_bytes": 0,
    # round 2: ``.tmp.<uuid>`` staging files and orphaned partials. They
    # occupy the same filesystem under the same cap and are reaped by age at
    # attach only, so over a boot that attaches once they are a component the
    # cap could not see at all.
    "staging_bytes": 0,
    # L3P: unindexed files a previous boot of the same identity left in a
    # persistent store (another group's private suffix); named, and outside
    # the W8b denominator -- see ``_l3p_inherited``.
    "inherited_bytes": 0,
    "inherited_entries": 0,
}

def _l3p_inheritance_from_env() -> Tuple[float, Tuple[str, ...]]:
    """L3P: ``(epoch, suffixes)`` the launcher published
    (``FLLIPER_PDFLIP_L3_EPOCH``, ``FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES``); ``(0.0,
    ())`` when either is missing or unreadable -- then nothing is inherited."""
    import json as _json

    try:
        epoch = float(os.environ.get("FLLIPER_PDFLIP_L3_EPOCH", "") or 0.0)
        sfx = _json.loads(os.environ.get("FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES", "") or "[]")
        sfx = tuple(str(x) for x in sfx if x)
    except (ValueError, TypeError):
        return 0.0, ()
    if epoch <= 0 or not sfx:
        return 0.0, ()
    return epoch, sfx


# How often an eviction run may print its proof line, in seconds. Suppressed
# runs are counted and printed with the next line (denominator law: a
# rate-limited emitter that prints no suppressed count turns a throttle into
# an apparent zero).
_EVICT_LOG_INTERVAL_S = 10.0
#: EVICT_OFFPATH: a lock-held batch of the background evictor ends after this many victims OR this much lock
#: time, whichever comes first (~28 us per unlink on the rig's L3, S1 29.09.: 6.3 GB / ~170k files in 4.8 s).
#: A reserve()/commit() behind it waits one batch -- at most one unlink past the time bound -- never a run.
_BG_EVICT_BATCH = 256

#: FORMHP-L3D POT: whoever has been used within so many seconds goes on, and so does what was written within them
GOES_ON_S = 600.0
#: ... so many files that stay are passed over in one go with the lock held, some 20 ms; whoever wanted to write goes without
POT_PASSES = 8192
#: ... and where a whole look through the folders has found nobody who may go, here or elsewhere, the next one comes so many seconds later
POT_REST_S = 30.0
#: a store that takes nothing new says so at once, and then once in so many seconds, with the number of files
SAY_FULL_S = 600.0


#: L3-PAIR (30.09., NF y3u 5bedac26f1): the per-page sidecars that the claim takes as ALL_PAGES
#: (``batch_exists_v2``: a KV page without one is worth nothing). The tag is ``PoolName.QSA_INDEXER``
#: with its dot, exactly as ``HiCacheFile._get_component_key`` builds the stem: ``{hash}.qsa_indexer{sfx}``
#: beside the KV page ``{hash}{sfx}``. Literal here so this module stays free of the backend import;
#: the unit test pins it to the enum.
_PAIR_SIDECAR_TAGS: Tuple[str, ...] = (".qsa_indexer",)


def _sidecar_kv_twin(stem: str) -> Optional[str]:
    """The KV page stem an ALL_PAGES sidecar stem belongs to, or None.

    ``{h}.qsa_indexer{sfx}`` -> ``{h}{sfx}``. The page hash carries no dot, so
    the tag must be the FIRST dot of the stem (a model name in the suffix,
    ``_Qwen3.8-...``, has dots of its own)."""
    for tag in _PAIR_SIDECAR_TAGS:
        i = stem.find(tag)
        if i > 0 and stem.find(".") == i:
            return stem[:i] + stem[i + len(tag):]
    return None


def _kv_sidecar_twins(stem: str) -> Tuple[str, ...]:
    """The ALL_PAGES sidecar stems of a KV page stem (``{h}{sfx}``), or ().

    A KV page stem has no dot before the suffix's leading underscore; every
    component stem (``{h}.mamba...``, ``{h}.qsa_indexer...``) has one."""
    u = stem.find("_")
    d = stem.find(".")
    if u <= 0 or (0 <= d < u):
        return ()
    return tuple(stem[:u] + tag + stem[u:] for tag in _PAIR_SIDECAR_TAGS)


def l2keep_fe_register(_fe) -> None:
    """EVICT-SPILL 1110 F0 FEATURE-EFFECT ``l3pair-l2keep`` (idempotent; the evictor books ``kept`` / ``kept_mib``, the pair gate books the
    metric): metric = how many NEW distinct KV stems the pair gate held back in a gate pass (``held_distinct`` growth; boot 7xc3c: 0 at 03:30,
    5921 at 03:55, 9144 at 04:13), Soll 0 -- a QSA twin whose KV page is still in L2 stays in L3, so no new page loses its index in both tiers."""
    if "l3pair-l2keep" in _fe._FEATURES:
        return

    def _verdict(f, win_s):
        c = f.counters
        v, why = _fe.default_verdict(f, win_s)
        return v, why, "kept=%d kept_mib=%.1f" % (int(c.get("kept", 0)), float(c.get("kept_bytes", 0)) / 1048576.0)

    _fe.register("l3pair-l2keep", "held_distinct_growth_per_gate_pass", 0.0, 0.0, cost="two_C_header_lookups_per_qsa_victim",
                 lower_is_better=True, physics_src="rule(a_twin_that_is_kept_cannot_be_lost)", verdict_fn=_verdict)


def _ap_key(stem: str) -> str:
    """L3ANCHOR-1102: the anchor book's key of a state stem (the page hash before the first dot)."""
    return stem.partition(".")[0]


_P0D_SAID: dict = {}


def _p0d_count(key: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.count("p0d-evict", key)
    except Exception:  # noqa: BLE001
        pass


def _ap_cap_now() -> int:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.max_per_path()


def _ap_dead_on() -> bool:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.dead_first_on()


def _ap_dead_scan_n() -> int:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.DEAD_SCAN_N


def _ap_dead_min_age() -> float:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.dead_min_age_s()


def _ap_probe_samples() -> int:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.PROBE_SAMPLES


def _ap_share_now() -> float:
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    return _ap.max_share()


def _p0d_note_evict(mtime, stem: str, size: int = 0) -> None:
    """P0D Fix 2 FEATURE-EFFECT ``p0d-evict``: the age of every evicted L3 file. Metric = files evicted at the age of <= 2 s per window,
    target 0 (boot A / 230az: mamba age_s=0 6171x, age_s=1 518x in 30 min = the anchor ping-pong). ``max_age_p50`` shows the order of age."""
    try:
        from flliper.srt import feature_effect as fe

        if "p0d-evict" not in fe._FEATURES:
            def _v(f, win_s):
                a = f.samples.get("age_s", [])
                young = int(f.counters.get("young", 0))
                extra = "evicted=%d young_le2s=%d age_p50=%.0f age_p90=%.0f path_cap_evicted=%d share_evicted=%d" % (
                    int(f.counters.get("evicted", 0)), young, fe.pct(a, 0.5), fe.pct(a, 0.9), int(f.counters.get("excess_evicted", 0)),
                    int(f.counters.get("share_evicted", 0)))
                if young:
                    return "IMPL_GAP", "%d file(s) evicted at the age of <= 2 s (new files die: the ping-pong)" % young, extra
                return "OK", "no file evicted at the age of <= 2 s", extra

            fe.register("p0d-evict", "young_evictions_per_window", 0.0, 0.0, cost="one_observe_per_evicted_file", lower_is_better=True,
                        physics_src="0(a_new_file_is_never_the_victim)", verdict_fn=_v)
        age = -1.0 if mtime is None else max(0.0, time.time() - float(mtime))
        if ".mamba" in stem and 0.0 <= age < 60.0:   # p0g-churn: an anchor copy taken again within a minute -- the write was wasted
            from flliper.srt.mem_cache import l3_anchor_policy as _apc

            _apc.churn_fe()
            fe.count("p0g-churn", "evicted_young")
            fe.count("p0g-churn", "young_bytes", float(size))
            fe.observe("p0g-churn", 1.0)
        fe.count("p0d-evict", "evicted")
        if age >= 0:
            fe.observe("p0d-evict", age, key="age_s")
            if age <= 2.0:
                fe.count("p0d-evict", "young")
                fe.observe("p0d-evict", 1.0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass



class PdFlipL3EvictorPauseRefused(RuntimeError):
    """NF review 3 (B): the background L3 evictor could not be parked at the sleep entry (named stop)."""


class _HandoffLock:
    """``threading.Lock`` plus a waiter count, so a looping holder can HAND the lock over.

    D-HEALTH 10.10. (boot dkr27bnvfp4dualvwweightsbar1fs10100032): the background evictor released ``_lock``
    between batches with ``time.sleep(0)`` and took it straight back. ``threading.Lock`` is not fair -- the
    releasing thread is running, the waiter has to be woken by the kernel first -- so PARK-DEMOTE's
    ``reserve()``/``commit()`` and the write-behind lost nearly every race: PARK-DEMOTE 16439 pages took
    9672 ms instead of ~2.3 s. ``handoff()`` (called WITHOUT the lock) returns once the threads that were
    waiting at the call have each been granted the lock, so the next batch starts behind them, not before.

    The uncontended path is the bare lock; only a thread that has to wait touches the condition.

    The unlink itself stays under the lock: outside it, a ``reserve()``+write+``commit()`` of the SAME stem
    between the index pop and the delayed ``os.remove`` would lose the new file while the index says it is
    there. Instead a batch ends after the current victim as soon as a thread waits (``waiting``), so the wait
    is one unlink, not one batch.
    """

    __slots__ = ("_lock", "_cv", "_waiting", "_contended_grants")

    def __init__(self):
        self._lock = threading.Lock()
        self._cv = threading.Condition(threading.Lock())
        self._waiting = 0
        self._contended_grants = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.acquire(False):
            return True
        if not blocking:
            return False
        with self._cv:
            self._waiting += 1
        got = False
        try:
            got = self._lock.acquire(True, timeout)
        finally:
            with self._cv:
                self._waiting -= 1
                if got:
                    self._contended_grants += 1
                self._cv.notify_all()
        return got

    def release(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    @property
    def waiting(self) -> int:
        """Threads blocked in ``acquire`` right now (a racy read -- a hint for a holder to end its batch)."""
        return self._waiting

    def handoff(self, timeout: float = 1.0) -> None:
        """Called without the lock: wait until every thread waiting NOW has been granted it (or ``timeout``)."""
        with self._cv:
            if self._waiting == 0:
                return
            target = self._contended_grants + self._waiting
            deadline = time.monotonic() + timeout
            while self._contended_grants < target and self._waiting > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    return
                self._cv.wait(left)

_BG_EVICT_BATCH_S = 0.005
# Above this, a wake re-scan says so. A PRICE TAG, NOT A BOUND: crossing it
# changes nothing about the scan (see ``rescan`` on why a deadline here would
# make a rank-uniform verdict depend on wall clock).
_RESCAN_SLOW_S = 2.0


def _parse_size_to_bytes(value: Any) -> int:
    """Parse a size to bytes via human_readable_int (e.g. '200G', '1Gi', '1048576').
    None / empty / '0' disables; an invalid value also disables (with a warning)."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    s = str(value).strip()
    if not s or s == "0":
        return 0
    try:
        return max(0, human_readable_int(s))
    except (argparse.ArgumentTypeError, ValueError):
        logger.warning(f"Invalid size {value!r} for HiCacheFile; disabling.")
        return 0


def _drop_checksum(path: str, size: int) -> None:
    """The checksum file beside a recurrent state goes with the state (L3-CSUM, hicache_storage; a page below ``L3_CSUM_MIN_BYTES`` has none, its sum is part of its own file). Left behind by every state that was
    evicted, 16 times as many of them lay in a store as states."""
    from flliper.srt.mem_cache.hicache_storage import L3_CSUM_MIN_BYTES, L3_CSUM_SUFFIX

    if int(size) >= L3_CSUM_MIN_BYTES:
        try:
            os.remove(path + L3_CSUM_SUFFIX)
        except OSError:
            pass                        # (none was written, or it cannot be removed: the next state of that name writes its own over it)


class LRUFileEvictor:
    """Bounds the on-disk size of a HiCacheFile directory via LRU eviction.

    Tracks one ``.bin`` file per suffixed key (oldest at the front of the LRU),
    enforces an optional byte cap and an optional free-space watermark, and
    unlinks the least-recently-used files to stay within those bounds. Eviction
    config comes from ``extra_config`` (per-backend, takes precedence) falling
    back to the ``FLLIPER_HICACHE_FILE_BACKEND_*`` env vars.
    """

    def __init__(
        self,
        file_path: str,
        config_suffix: str,
        *,
        tp_rank: int,
        writes_shared_keys: bool,
        pp_rank: int = 0,
        attn_cp_rank: int = 0,
        kv_config_suffix: Optional[str] = None,
        scan_suffixes: Optional[Iterable[str]] = None,
        old_suffixes: Optional[Iterable[str]] = None,
        good_suffixes: Optional[Dict[str, str]] = None,
        kept: Optional[Dict[str, str]] = None,
        extra_config: Optional[dict] = None,
        on_evict: Optional[Callable[[str], None]] = None,
        writer_count: int = 1,
        path_for_stem: Optional[Callable[[str], str]] = None,
        iter_existing: Optional[
            Callable[[], Iterable[Tuple[str, os.stat_result]]]
        ] = None,
        iter_staging: Optional[Callable[[], Iterable[os.stat_result]]] = None,
        pins: Optional[Any] = None,
        require_watermark: bool = False,
    ) -> None:
        # the pin ledger, or None. None is the default and every code
        # path guards on it, so a store without checkpoints behaves exactly as
        # before -- no extra lookup on the eviction hot path.
        self._pins = pins
        self.file_path = file_path
        self.config_suffix = config_suffix
        # F7 / W8b: the canonical KV pages and GDN blobs end with the KV
        # suffix, which drops the geometry terms the per-rank config_suffix
        # still carries. The scan below must accept BOTH or it indexes only
        # this rank's draft files -- measured on the store of record: 104,267
        # of 124,610 files (83.7 %) matched no rank's config_suffix and were
        # therefore outside every byte bound this process can apply.
        self.kv_config_suffix = kv_config_suffix
        # WHOSE FILES DOES THIS INDEX BOUND -- THIS RANK'S, OR THE GROUP'S?
        # When exactly one rank of a group evicts (``writes_shared_keys``), the
        # pair above is the WRONG population: it is this rank's own tail, so
        # the sole owner indexes its own suffixed files and nobody indexes
        # anyone else's. Measured on the production classes at 69447a36 (group
        # D, tp_size=3, canonical page on, 40 own draft pages per rank): 120
        # files on disk, 40 in the owner's index, 80 outside every byte bound
        # any process in the group can apply -- a NEW unbounded-disk class, on
        # the sole carrier's filesystem, introduced by electing one owner
        # without widening what that owner may see. The caller that knows the
        # geometry therefore injects the GROUP's full suffix set
        # (``HiCacheStorage._group_scan_suffixes``); a caller that does not
        # keeps the per-rank pair, which is the correct population exactly when
        # every rank is its own owner.
        if scan_suffixes is not None:
            self._scan_suffixes: Tuple[str, ...] = tuple(
                dict.fromkeys(s for s in scan_suffixes if s)
            )
            self._scan_population_is_group_wide = True
        else:
            self._scan_suffixes = tuple(
                dict.fromkeys(s for s in (config_suffix, kv_config_suffix) if s)
            )
            self._scan_population_is_group_wide = False
        # FORMHP-END-ANCHOR (``mem_cache/l3_key_rule.py``): the names files had under an earlier rule for their content. Nobody reads them any more, and no
        # start may take them away: they are this index's like its own, counted against the cap -- and the first to go, one by one, when room is needed.
        self._old_suffixes: Tuple[str, ...] = tuple(dict.fromkeys(x for x in (old_suffixes or ()) if x and x not in self._scan_suffixes))
        self._new_suffixes = self._scan_suffixes
        if self._scan_suffixes:                       # (none: this index takes every name as it is)
            self._scan_suffixes = self._scan_suffixes + self._old_suffixes
        #: those of them this index holds, oldest first (filled where the index is filled)
        self._old_stems: OrderedDict[str, None] = OrderedDict()
        self.old_evicted = 0
        # ... but where such a rule's pages are still right (``l3_key_rule.GOOD_RULES``; ``good_suffixes``: the suffix then -> today's), a file is read as long as the present rule has none of
        # that page: here, in the L3 index and in the arena it goes by the page's name of today, in the order of its age like every other. ``kept``: that name -> the file's own. The
        # backend, which makes the paths, holds the same dict; a journal names the file.
        self._good: Dict[str, str] = dict(good_suffixes or {})
        self._good_tails: Tuple[str, ...] = tuple(self._good)
        self.kept: Dict[str, str] = kept if kept is not None else {}
        self._tp_rank = tp_rank
        self._pp_rank = pp_rank
        self._attn_cp_rank = attn_cp_rank
        self._on_evict = on_evict
        # Every rank that writes into this directory shares one filesystem, so
        # by default the configured cap is split between them (see _load_config).
        self._writer_count = max(1, int(writer_count))
        # The backend owns the on-disk layout (sharded subdirectories, legacy
        # flat files); it injects how a key stem maps to a path and how to
        # enumerate what is already there. The defaults below describe the
        # PRE-SHARDING flat layout only -- a caller whose store is sharded must
        # inject BOTH, or the scan will not see its sharded files (they stay
        # untracked, hence never evictable) and eviction will unlink paths that
        # do not exist. ``HiCacheFile`` injects both.
        self._path_for_stem = path_for_stem or (
            lambda stem: os.path.join(self.file_path, f"{stem}.bin")
        )
        self._iter_existing = iter_existing or self._iter_existing_flat
        # L3P (N1/N2): what counts as INHERITED is published by the launcher
        # once for every rank, before any rank starts: the group-wide attach
        # epoch and the suffixes the previous boot's groups scanned. Unset =
        # nothing is inherited (the old behaviour).
        self._l3_epoch, self._l3_inherited_suffixes = _l3p_inheritance_from_env()
        # round 2, SHOULD_FIX 8: the ``.bin`` walk above is not the whole
        # directory. ``HiCacheFile`` writes every page through a
        # ``<final>.tmp.<uuid>`` staging file and reaps orphaned partials BY AGE
        # AT ATTACH ONLY (hicache_storage.py, ``_partial_ttl_s``). Under Weg 2
        # the process attaches once and runs for hours, so between attaches that
        # component sits on the same filesystem under the same operator cap and
        # was outside ``seen_bytes`` entirely. Injected rather than assumed: the
        # evictor does not know the backend's staging naming, and a store that
        # injects nothing keeps the pre-existing population exactly.
        self._iter_staging = iter_staging
        # Free-space watchdog state: a latch, so a full disk produces one loud
        # error and cheap refusals instead of a per-page warning flood.
        self._write_stopped = False
        self._last_free_probe = 0.0
        self._refused_since_stop = 0
        # the pin ledger, or None. None is the default and every code
        # path below is written so that a store without one behaves exactly as
        # it did before pins existed -- this is a protection added to the
        # evictor, not a change to how it evicts.
        self._pins = pins

        # F7: ranks that write the SAME physical files centralize LRU
        # bookkeeping on rank 0; ranks that own their files via the suffix each
        # keep their own index. The predicate used to read ``is_mla_model``,
        # which was a correct proxy only while MLA was the one way ranks could
        # share a file. Under the canonical page a GQA model's ranks share
        # files too, so the proxy made every rank an owner: six private LRU
        # indices over one directory, each evicting against a cap divided by a
        # different tp_size. ``writes_shared_keys`` (mem_cache/pdflip_store_gates)
        # is the one definition of that question.
        # THE ELECTION IS OVER THE GROUP'S FULL RANK IDENTITY, NOT THE TP AXIS.
        # ``tp_rank == 0`` alone elects a single owner only when the fan-out is
        # TP. Weg 2's prefill group is pp_size=3, tp_size=1: all three stages
        # have tp_rank == 0, so a tp-keyed election makes all three owners of
        # one directory -- three private LRU indices, each carrying the whole
        # operator cap and each unlinking victims the other two still count,
        # and the W8b coverage gate graded three times at three moments (a
        # reading near the floor could refuse one stage and pass the others,
        # which is a rank disagreement rather than a stop). The tree already
        # names this exact trap for the directory-creation guard
        # (hicache_storage.py: "with pure PP every stage has tp_rank == 0 and
        # attn_cp_rank == 0, so all three ranks elect THEMSELVES"); the same
        # sentence is true here. One directory, one index, one owner.
        self._writes_shared_keys = bool(writes_shared_keys)
        self._is_storage_owner = (not self._writes_shared_keys) or (
            tp_rank == 0 and pp_rank == 0 and attn_cp_rank == 0
        )
        # 28.09. THE INDEX IS PERSISTED IN THE STORE (store_journal.py): every
        # writing rank of a shared-key store appends write-ahead lines to its own
        # journal; an attach loads snapshot + journals instead of walking, the
        # wake reads the other journals' new lines, and the D group's owner
        # rewrites the snapshot and compacts. FLLIPER_PDFLIP_STORE_JOURNAL=0: walk.
        self._journal: Optional[_sj.JournalWriter] = None
        self._journal_reader: Optional[_sj.JournalReader] = None
        self._journal_items: Optional[list] = None
        self._journal_source = ""
        if self._writes_shared_keys and _sj.enabled():
            _group = (os.environ.get("FLLIPER_PDFLIP_GROUP", "") or "g").strip() or "g"
            self._journal = _sj.JournalWriter(
                file_path, f"{_group}-t{tp_rank}-p{pp_rank}-c{attn_cp_rank}")
            self._journal.name_of = self.file_name
            if self._is_storage_owner and not self._journal.failed:
                self._journal_reader = _sj.JournalReader(file_path, self._journal.path)

        # suffixed_key -> allocated disk bytes; oldest at front.
        self._lru: OrderedDict[str, int] = OrderedDict()
        self._pending_writes: Set[str] = set()
        self._total_bytes: int = 0
        # D-HEALTH 10.10.: handed over between background-eviction batches (see _HandoffLock).
        self._lock = _HandoffLock()

        # THE CAP BOUNDS THE DIRECTORY, AND A SECOND OWNER IS THE OTHER
        # HALF OF THE DIRECTORY. F7 elects one evictor per shared-key GROUP,
        # and Weg 2 runs TWO groups over ONE store: P's rank 0 and D's rank 0
        # each construct an evictor over ``$FLLIPER_RIG_ROOT/hicache-weg2/<tag>``, each
        # takes the operator's whole ``max_size`` (``writer_count`` divides the
        # cap over the ranks INSIDE a group -- an axis that is 1 for both Weg-2
        # groups -- and never over the groups sharing the directory), and each
        # counted only what IT had written since ITS attach. Measured on boot
        # weg2sb5h: 40,429,487,490 B apparent / 36,622,785,536 B allocated
        # against max_size=30,150,131,852 B -- 1.34x the cap in the very unit
        # the cap is enforced in, across 655,982 files, with ZERO refusals of
        # any kind on either group, which is the PREDICTED outcome of two full
        # caps rather than an anomaly.
        #
        # CORRECTION, ROUND 2 -- THE FIRST CUT OF THIS COMMENT CLAIMED THE TWO
        # GROUPS' SCAN SUFFIXES ARE "DISJOINT". THEY ARE NOT, and the claim was
        # load-bearing for which half of this fix does the work. Under the
        # canonical KV page ``_build_key_suffixes`` (hicache_storage.py) DROPS
        # ``_{tp_rank}_{tp_size}`` and ``_{pp_size}_{pp_rank}`` from
        # ``kv_config_suffix`` exactly when ``canonical_kv_page is not None``,
        # and ``_suffix_for_key`` routes canonical KV keys AND shared mamba keys
        # there; does the same for the draft suffix. Both group logs of
        # boot weg2sb5h print it ("canonical KV page active: ... KV keys
        # carry content only (no tp/pp suffix)", P PP0-2, D
        # TP0-2). So P's and D's suffix sets INTERSECT on the suffix carrying
        # the store's bulk (~94 % of it by the fork's own 940:60 page:draft
        # ratio), and only the per-rank ``config_suffix`` files are group-
        # private. Two consequences, both against the first cut's framing:
        #
        #   (a) After a census the shared bulk lands in ``_lru`` -- the cap
        #       bounds it through ``_total_bytes``, not through the term below.
        #       The term below carries only the group-private residue.
        #   (b) Those indexed entries are the SIBLING's live pages, and this
        #       store is Weg 2's handback carrier. ``_census_existing_files``
        #       sorts oldest-``st_mtime``-first, so they sort FIRST and a naive
        #       ``_evict_locked`` would unlink the pages P wrote for D to load,
        #       while the sibling's own ``_total_bytes`` still counted them.
        #       That is a phantom cap AND a destroyed carrier -- strictly worse
        #       than the 1.34x it replaces. Hence ``_foreign_indexed``: an
        #       indexed entry this owner did not write is COUNTED and never
        #       UNLINKED, and when what it cannot reclaim already fills the cap
        #       the write is refused BY NAME. Bounded and loud beats reclaimed
        #       and wrong.
        #
        # The unit was never wrong: ``_allocated_size`` has charged
        # ``max(st_blocks * 512, st_size)``. The POPULATION was. So
        # the cap is enforced against the bytes MEASURED in the directory --
        # every ``.bin`` under it whatever its suffix, plus the staging files
        # the ``.bin`` walk cannot see -- and these terms carry the parts of
        # that measurement the index does not cover or may not reclaim. It is a
        # MEASUREMENT, not a protocol: no lease, no cross-process bookkeeping,
        # no declared owner count that could be misconfigured (a declared owner
        # count is a configuration that can be wrong in exactly the way that
        # produced a refusal on "second owner detected" would refuse
        # every Weg-2 boot, since two owners over one directory IS the design).
        #
        # REFRESHED AT THE CENSUS, WHICH IS WHY THE WAKE RE-SCAN IS WIRED.
        # A sleeping group performs no writes (``rescan``), so within one awake
        # period these numbers are constants and re-walking 655k files per page
        # would buy nothing. They go stale exactly across a sleep, and the wake
        # is where ``rescan`` corrects them.
        self._enforced_foreign_bytes: int = 0
        # Indexed here, written by the sibling GROUP: counted, never unlinked.
        # Stems, so ``_evict_one_lru_locked`` can answer per victim; the strings
        # are the same objects ``_lru`` holds, so this costs a set table and not
        # a second copy of 655k names.
        self._foreign_indexed: Set[str] = set()
        self._foreign_indexed_bytes: int = 0
        # Staging/partial bytes measured at the last census (see _iter_staging).
        self._staging_bytes: int = 0
        # Named-refusal counter, so "0 refusals" in a boot log is a fact about
        # what happened rather than about what the log level emitted.
        self._cap_refusals: int = 0
        self._cap_said: Tuple[float, int] = (0.0, 0)                     # (when a line last said so, and how many it had been by then)
        # SHOULD_FIX 7: min_free refusals are a DIFFERENT POPULATION from cap
        # refusals and were reported through ``_refused_since_stop``, which the
        # watchdog ZEROES on recovery -- so a boot could refuse thousands of
        # pages on the watermark and still read 0. Cumulative, never reset,
        # reported beside the cap counter under its own name.
        self._min_free_refusals: int = 0
        self._last_evict_log = 0.0
        self._evict_runs_suppressed = 0
        # EVICT_OFFPATH (29.09.): the bulk eviction leaves reserve() for a thread no reset joins (see environ).
        self._evict_offpath = bool(envs.FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH.get())
        # L3-PAIR (30.09.): a KV page's QSA index page shares its lifetime (see _evict_one_lru_locked).
        self._pair_evict = bool(envs.FLLIPER_HICACHE_L3_SIDECAR_PAIR_EVICT.get())
        self._pair_deferred = 0      # sidecar victims kept because their KV page is on disk
        self._pair_with_kv = 0       # sidecars unlinked in the same step as their KV page
        self._pair_logged = (0, 0, 0)
        # EVICT-SPILL 1110 F0: ``stems -> [COMPLETE in an L2 arena of this process]`` (HiCacheFile injects it; C header reads, no lock, no I/O).
        # A QSA index file whose KV page is COMPLETE in L2 while the index page itself is not is NEVER the victim (see _pair_l2_keep_locked).
        self._pair_l2_live = None
        # FORMHP-L2-ROOM: HiCacheFile sets it -- does a page leave host RAM right now because this file is there? Then it is not this file's turn (:meth:`_out_of_index_locked`).
        self._relied_on: Optional[Callable[[str], bool]] = None
        self._pair_l2_deferred = 0   # QSA files kept (as victims and as the sidecar of an evicted KV file) for that reason
        self._pair_l2_kept_bytes = 0
        self._pair_l2_booked = (0, 0)
        # L3ANCHOR-1102 (``mem_cache/l3_anchor_policy``): mamba anchors -- surplus ones first, the deepest anchor of a
        # live path never. The book is the process-wide lineage the tree notes into; None = policy off.
        self._anchor_book = None
        self._anchor_skips = 0       # leaf anchors the LRU head offered and this run passed over (soft: ordering only)
        self._anchor_soft_off = False  # the leaf pass: leaves may go, oldest last access first
        self._anchor_leaf_evicted = 0
        self._excess_plan = None          # P0D Fix 2: [monotonic t, victims (oldest book time first), next index]
        self._anchor_excess_evicted = 0
        self._anchor_share_evicted = 0
        self._policy_kind = "path"
        self._anchor_alive_l2 = None   # P0E: hicache_storage sets it: stems -> [COMPLETE in an L2 arena] (the tier the evictor cannot see)
        self._anchor_dead_evicted = 0
        self._anchor_orphans_evicted = 0
        self._qsa_seen = False
        self._health_at = -1e9
        self._anchor_book_cascade_seen = False
        self._dead_scan_n = _ap_dead_scan_n()
        self._dead_stats = {"scanned": 0, "dead": 0, "alive": 0, "ms": 0.0, "scans": 0}
        self._dead_blocked = None
        self._on_policy_evict = None   # P0D Fix 2: hicache_storage sets it (decline the rewrite of a policy-evicted anchor)
        self._anchor_census_at = -1e9
        self._dead_line_at = -1e9
        self._dead_line_kind = ""
        self._anchor_census_cache = None   # review M1: (monotonic t, census) -- recomputed at most every _ANCHOR_PLAN_TTL_S
        self._anchor_surplus = 0     # surplus anchors taken ahead of the LRU order
        self._anchor_logged = (0, 0)
        self._anchor_pruned_at = 0.0
        self._anchor_skips_run = 0
        self._rule_skipped_run = 0        # RULE HOLD: rule holders / their KV pages passed over in this run (the last-resort pass is due when > 0)
        self._bg_evict_event = threading.Event()
        self._bg_evict_thread: Optional[threading.Thread] = None
        self._bg_evict_runs = 0
        self._bg_evict_reclaimed = 0
        #: L3EVICTOR-BG-1103: rounds a batch/report error ended early; the loop itself ALWAYS continues (a report
        #: is an instrument, instruments never stop an eviction -- same rule as _note_evicted_file's try/except).
        self._bg_report_errors = 0
        self._last_bg_evict_log = 0.0
        # NF review 2 (29.09.): pause/drain/resume. _bg_cv guards _bg_paused/_bg_busy; a batch starts only while
        # not paused, and drain() returns once no batch is running -- so a paused evictor touches nothing.
        self._bg_cv = threading.Condition()
        # NF review 3 (A): holds by reason, not one bool -- a transient walk hold ("walk", "seed") must not lift
        # the sleep hold ("dormant"); the evictor runs only while NO hold is set. "dormant" is a flag (set at the
        # sleep entry, cleared only by the wake rescan); the others count (nested walks).
        self._bg_holds: dict = {}
        self._bg_busy = False
        # FORMHP-L3D POT (:meth:`join_pot`): this store shares its cap with those of other models. What it has named to go next, all of it before the run is over: (the turn that used it last, the file's time, the stem)
        self._pot = None
        self._pot_ended = False
        self._pot_next: Deque[Tuple[int, int, str]] = deque()
        self._pot_stays: Optional[int] = None
        self._pot_rests = 0.0                                            # (no look before that: the last one has found nobody)
        #: how much room it wants in front of its cap when it looks: "start" none, what fits stays; "write" half of it; "pause" all of it
        self._pot_wants = "start"
        self._pot_wrote = False                                          # (this server has written something)
        self._pot_passed = 0                                             # (files passed over in this go)
        #: the pages of the conversations that have been used since it has looked or within GOES_ON_S, and when: they stay, whatever it has named. ``pot_looks``: asked in front of each look
        self._pot_used: Dict[str, float] = {}
        #: what was named and did not go within GOES_ON_S, by the turn that used it last, and when: a sibling group's, pinned, or kept by a rule. The next look has somebody else in its place
        self._pot_kept: Dict[int, float] = {}
        self.pot_looks: Callable[[], None] = lambda: None
        #: the files' times say when their conversation was last used, and are given by HiCacheFile alone (``_l3_give_times``)
        self.keep_times = False
        #: (time, stem, bytes) of every file as the journal knew them at the start, the oldest first; None: there was a walk, which had the files' own times
        self.attach_ages: Optional[List[Tuple[float, str, int]]] = None

        self._load_config(extra_config or {})

        self._eviction_configured = self.max_size_bytes > 0 or self.min_free_bytes > 0
        if require_watermark and not self._eviction_configured:
            # refused, not auto-armed. Arming needs a NUMBER, and there
            # is no honest source for one here. `max_size` would have to be
            # invented; `min_free` likewise; and the one derivation that does
            # exist -- `_clamp_max_size_to_fs` -- clamps a cap that was already
            # given and is not itself a bound, since the filesystem's own
            # capacity permits the store to consume all of it. An invented
            # default would read to the next operator as a considered budget.
            #
            # Refusing costs a launch. Not refusing costs the retention tier:
            # with a small staging host tier in front, this store holds the
            # only copy, and an unbounded store fills its filesystem until
            # `HiCacheFile.set` starts rolling back reservations on ENOSPC --
            # which the ack path reports as a partial backup, i.e. as a cache
            # miss. The capacity loss would be silent and permanent.
            raise ValueError(
                "--hicache-host-role staging requires a bounded file backend, "
                "and this one has no watermark: neither `max_size` nor "
                "`min_free_space` is set (checked in the per-backend "
                "extra_config first, then in "
                "FLLIPER_HICACHE_FILE_BACKEND_MAX_SIZE / "
                "FLLIPER_HICACHE_FILE_BACKEND_MIN_FREE_SPACE).\n"
                "Under 'staging' the pinned host tier is a small write-through "
                "buffer and THIS store is the retention tier, so an unbounded "
                "store is not a cache that grows -- it is the only copy of the "
                "cache, growing until the filesystem is full. At that point "
                "writes are refused page by page and the retention loss shows "
                "up as a hit-rate decay, not as an error.\n"
                'Set one, e.g. --hicache-storage-backend-extra-config \'{"max_size": '
                '"200G"}\' or \'{"min_free_space": "100G"}\'. No default is '
                "chosen for you: the right number depends on what else shares "
                "this filesystem, which this process cannot know."
            )
        self._eviction_enabled = self._eviction_configured and self._is_storage_owner
        if self._eviction_configured and not self._is_storage_owner:
            logger.info(
                f"HiCacheFile rank tp={self._tp_rank} pp={self._pp_rank} "
                f"cp={self._attn_cp_rank}: this group writes SHARED keys, so the "
                f"LRU index and eviction for this directory belong to the "
                f"group's rank 0. This rank keeps no index; it still writes the "
                f"bytes only it holds (its extent of a shared page, its own "
                f"suffixed files), untracked here."
            )

        # W8: on a shared-key store the operator's cap is not advisory. The
        # clamp below silently serves a SMALLER budget than the launch line
        # asked for, which is the right answer while this tier is a cache in
        # front of a recomputable prefix and the wrong one when it is the only
        # carrier between two process groups: the loss then appears weeks later
        # as a hit-rate decay with the operator's own number still on screen.
        # Refuse first, clamp only where a clamp is still honest.
        #
        # GRADED BY EVERY RANK OF THE GROUP, ABOVE THE OWNER-ONLY RETURN. Once
        # the election runs over the full rank identity, exactly ONE rank of a
        # shared-key group reaches the code below; a refusal placed there kills
        # rank 0 while ranks 1..n-1 build their backend and walk into the next
        # collective, which is a rank disagreement rather than a stop (the rule
        # §0). The three
        # inputs here are rank-invariant by construction -- the same
        # extra_config/env numbers and the same filesystem -- so every rank
        # computes the same verdict and they refuse together.
        #
        # W8b MOVES WITH IT ONLY WHERE THE POPULATION IT GRADES IS THE GROUP'S.
        # Its census is filtered by ``_scan_suffixes``. While that was this
        # rank's own tail, a non-owner walking the same directory graded a
        # DIFFERENT population, so a shared verdict was not available and the
        # gate had to stay the owner's alone -- at the cost of a lone-rank raise
        # at attach (measured at 69447a36 over a store this group had used once:
        # rank 0 raised PdFlipStoreIndexBlind at 33.3 % while ranks 1 and 2
        # constructed and walked on). With the group's suffix set injected, the
        # numerator, the denominator and the filter are all properties of the
        # DIRECTORY and the group geometry, so every rank computes one census
        # and they refuse together. Where no group set was injected the old
        # asymmetry is still real, so the gate stays below the return there.
        scanned: Optional[List[Tuple[float, str, int]]] = None
        if self._eviction_configured and self._writes_shared_keys:
            check_store_cap_fundable(
                self.file_path, self.max_size_bytes, self.min_free_bytes
            )
            if self._scan_population_is_group_wide:
                scanned = self._attach_census()
                self._check_index_coverage()

        if not self._eviction_enabled:
            if scanned is None and self._good_tails:
                self._attach_census()   # (no index is kept here, but the names of the files of an earlier rule that are still read are learned)
            self._journal_items = None  # a non-owner graded; it keeps no index
            return

        self._cap_given = self.max_size_bytes
        if self._shares_a_pot():                                         # (what a start takes away has to be the pot's word, not the cap of a store by itself: it may have grown beyond that where the others left it room)
            self.max_size_bytes = max(self.max_size_bytes, _l3_pot.limit())
        self._clamp_max_size_to_fs()

        if scanned is None:
            scanned = self._attach_census()
        self._install_census(scanned)
        self.attach_ages = None if self._journal is None or self._journal_source.startswith("walk") else scanned
        self._journal_after_attach()
        self._anchor_book_attach()
        # W8b: the index is what the cap is enforced against, so a cap over a
        # fraction of the directory is not a cap. Armed only for a shared-key
        # store: where every rank legitimately owns its own suffixed files,
        # seeing a third of the directory is correct, not blind. Already graded
        # above when the population was the group's.
        if self._writes_shared_keys and not self._scan_population_is_group_wide:
            self._check_index_coverage()
        with self._lock:
            if (
                self.max_size_bytes > 0
                and self._directory_bytes_locked() > self.max_size_bytes
            ):
                self._evict_locked(0)
            if self.min_free_bytes > 0:
                self._enforce_free_space_locked(0)
        logger.info(
            f"HiCacheFile eviction enabled: cap={self.max_size_bytes} B "
            f"({self.max_size_scope} scope, {self._writer_count} writer ranks), "
            f"watermark={self.eviction_ratio:.2f}, min_free={self.min_free_bytes} B, "
            f"existing={self._total_bytes} B ({len(self._lru)} entries, "
            f"allocated bytes), foreign={self._enforced_foreign_bytes} B "
            f"(directory bytes this index does not cover; enforced against the "
            f"cap, reclaimable only by their own owner), "
            f"foreign_indexed={self._foreign_indexed_bytes} B "
            f"({len(self._foreign_indexed)} entries the sibling group wrote "
            f"under the shared #706 suffix -- counted, never unlinked here; 0 "
            f"at attach by construction and non-zero only after a wake "
            f"re-scan), staging={self._staging_bytes} B, "
            f"directory={self._directory_bytes_locked()} B, "
            f"census_walk_s={(getattr(self, '_scan_census', None) or {}).get('walk_s', 0)}, "
            f"inherited={(getattr(self, '_scan_census', None) or {}).get('inherited_bytes', 0)} B"
            f"{f', {len(self._old_stems)} files from before the present rule for what a page holds: kept, counted, never read, the first to go when room is needed' if self._old_stems else ''}"
        )

    def _load_config(self, extra: dict) -> None:
        # extra_config (per-backend) takes precedence over env vars.
        def _cfg(key, env):
            val = extra.get(key)
            return env.get() if val is None else val

        self.max_size_bytes = _parse_size_to_bytes(
            _cfg("max_size", envs.FLLIPER_HICACHE_FILE_BACKEND_MAX_SIZE)
        )
        self.min_free_bytes = _parse_size_to_bytes(
            _cfg("min_free_space", envs.FLLIPER_HICACHE_FILE_BACKEND_MIN_FREE_SPACE)
        )

        # max_size bounds the DIRECTORY, not one rank. Every TP rank builds its
        # own evictor over the same directory and only ever sees its own
        # suffixed files, so an undivided cap is spent once per rank: a TP=3 run
        # configured with 100Gi put ~294 GiB on disk (task). Split the cap
        # between the ranks that write here. "per_rank" restores the old
        # multiplying behaviour for anyone who wants a budget per rank.
        scope = extra.get("max_size_scope")
        scope = "shared" if scope is None else str(scope).strip().lower()
        if scope not in ("shared", "per_rank"):
            logger.warning(
                f"Unknown max_size_scope {scope!r} for HiCacheFile; using 'shared'."
            )
            scope = "shared"
        self.max_size_scope = scope
        if scope == "shared" and self._writer_count > 1 and self.max_size_bytes > 0:
            shared_total = self.max_size_bytes
            self.max_size_bytes //= self._writer_count
            logger.info(
                f"HiCacheFile max_size {shared_total} B is shared across "
                f"{self._writer_count} ranks writing to {self.file_path!r}: "
                f"{self.max_size_bytes} B for this rank. Pass "
                f'"max_size_scope": "per_rank" to budget each rank separately.'
            )

        ratio_raw = _cfg(
            "eviction_ratio", envs.FLLIPER_HICACHE_FILE_BACKEND_EVICTION_RATIO
        )
        try:
            self.eviction_ratio = float(ratio_raw)
        except (TypeError, ValueError):
            self.eviction_ratio = 0.9
        if not (0.0 < self.eviction_ratio <= 1.0):
            self.eviction_ratio = 0.9

    def _clamp_max_size_to_fs(self) -> None:
        """Clamp max_size to the filesystem capacity so a too-large cap can't OOM tmpfs."""
        fs = self._fs_stats()
        if fs is not None and self.max_size_bytes > 0:
            safe_max = max(0, fs[0] - self.min_free_bytes)
            if self.max_size_bytes > safe_max:
                logger.warning(
                    f"HiCacheFile max_size exceeds filesystem capacity; "
                    f"clamping to {safe_max} B."
                )
                self.max_size_bytes = safe_max

    @property
    def write_stopped(self) -> bool:
        """True when the free-space watchdog has latched writes off."""
        return self._write_stopped

    @staticmethod
    def _allocated_size(st: os.stat_result) -> int:
        """Disk bytes a file occupies: the larger of its blocks and its length.

        The filesystem charges allocated blocks, not apparent length. On the
        incident filesystem (ZFS) the 512-byte ``.draft`` pages each occupied
        8704 bytes -- accounting them at apparent size undercounted real usage by
        17x, and there were 5.8 million of them. ``st_blocks`` is always in
        512-byte units, whatever the filesystem's own block size is.

        ``st_blocks`` alone is not enough: filesystems with delayed allocation
        (ZFS again) report a single block for a file that was just written and
        has not reached a transaction group yet. Never go below the payload
        length, so a fresh write is charged at least what its data must cost and
        the next scan of that file corrects it upward.
        """
        blocks = getattr(st, "st_blocks", None)
        if blocks is None:
            return st.st_size
        return max(int(blocks) * 512, st.st_size)

    def _directory_bytes_locked(self) -> int:
        """The bytes the cap is enforced against. Caller holds ``_lock``.

        The operator configures ONE ``max_size`` for ONE directory, so
        that is the population the cap must bound -- this index's entries PLUS
        the directory bytes it does not cover. The second term is 0 on every
        store with a single eviction owner, which is every non-Weg-2 shape and
        the whole pre- behaviour; it is non-zero exactly where a sibling
        group owns part of the same directory, which is the case the cap could
        not see and where the store reached 1.34x its cap with no refusal.

        Not the same question as what this owner can RECLAIM: that is
        ``_total_bytes`` MINUS ``_foreign_indexed_bytes``, because a file
        outside this index belongs to the sibling's LRU and unlinking it here
        would be the twin bookkeeping F7 removed -- and, since round 2, so does
        an indexed file the sibling wrote. The gap between the two is why an
        over-cap write is refused BY NAME rather than compensated.
        """
        return (
            self._total_bytes + self._enforced_foreign_bytes + self._staging_bytes
        )

    def _unreclaimable_bytes_locked(self) -> int:
        """Directory bytes this owner counts and cannot free. Caller holds lock.

        The pre-check before an eviction run: when this number alone plus the
        pending write already exceeds the cap, evicting every page this owner
        DOES own would cost the whole cache and still not fund the write. Three
        terms, three provenances -- the sibling group's unscanned suffixes, the
        sibling group's pages under the shared suffix, and the backend's
        staging files -- and none of them is this owner's to unlink.
        """
        return (
            self._enforced_foreign_bytes
            + self._foreign_indexed_bytes
            + self._staging_bytes
        )

    def _anchor_accounting_locked(self) -> dict:
        """L3ANCHOR-1102 honest accounting: the bytes the mamba ANCHORS hold of the cap, split by what eviction may do
        with them. ``state_*`` = every indexed state blob (``.mamba`` stem, known to the book or not), ``hard_*`` = the
        deepest anchors of running/queued requests -- the ONLY undeliverable ones, so they alone leave
        ``reclaimable_bytes`` -- ``leaf_*`` = leaves (evicted last, by LRU, never refused), ``surplus_*`` = what the
        next eviction takes first, ``legacy_*`` = unknown to the book (plain LRU). Caller holds _lock; O(entries)."""
        out = {"state_entries": 0, "state_bytes": 0, "hard_entries": 0, "hard_bytes": 0, "leaf_entries": 0,
               "leaf_bytes": 0, "surplus_entries": 0, "surplus_bytes": 0, "legacy_entries": 0, "legacy_bytes": 0,
               "aged_entries": 0, "aged_bytes": 0}   # P0D Fix 2: aged = past its grace / inner, ordinary LRU candidates (the policy's victims)
        book = self._anchor_book
        # L3EVICTOR-BG-1103: this runs WITHOUT ``_lock`` from the BG report -- ``_bg_evict_report`` drops the lock
        # before logging and ``_anchor_report`` builds this accounting in that unlocked stretch, while the writer
        # paths mutate the index under the lock. Iterate a SNAPSHOT of the index instead of the live OrderedDict:
        # a concurrent insert/delete cuts a direct iteration off mid-pass ("OrderedDict mutated during iteration",
        # boot 230ao3 l3_evictor death) and one report line would end the whole eviction loop. The COPY itself can
        # be interrupted too, so retry it a bounded number of times; each attempt is one O(entries) pass -- the
        # same order as the iteration that follows, and callers already holding the lock paid that pass anyway
        # (``stats()`` -> ``_stats_locked`` runs this under the lock, where the copy cannot even be interrupted).
        # After the copy the loop only reads tuples and asks the book (its own lock), so late writes cannot bite.
        items = None
        for _attempt in range(4):
            try:
                items = list(self._lru.items())
                break
            except RuntimeError:  # mutated mid-copy -- copy again from a consistent state
                continue
        if items is None:
            return out  # four uncontended-enough copies failed this round: say nothing rather than half-count
        for stem, size in items:
            if ".mamba" not in stem:
                continue
            out["state_entries"] += 1
            out["state_bytes"] += size
            if stem in self._foreign_indexed or book is None:
                continue
            k = _ap_key(stem)
            if k not in book or self._is_old(stem):
                out["legacy_entries"] += 1   # written before the policy / by another process: plain LRU
                out["legacy_bytes"] += size
            elif book.hard_protected(k):
                out["hard_entries"] += 1
                out["hard_bytes"] += size
            elif book.protected(k):
                out["leaf_entries"] += 1
                out["leaf_bytes"] += size
            elif book.is_surplus(k):
                out["surplus_entries"] += 1
                out["surplus_bytes"] += size
            else:
                out["aged_entries"] += 1
                out["aged_bytes"] += size
        return out

    def _stats_locked(self) -> dict:
        """``stats()`` for callers already holding ``_lock``."""
        _anc = self._anchor_accounting_locked()
        return {
            **{"anchor_" + k: v for k, v in _anc.items()},
            "configured": self._eviction_configured,
            "enabled": self._eviction_enabled,
            "is_storage_owner": self._is_storage_owner,
            "max_size_bytes": self.max_size_bytes,
            "max_size_scope": self.max_size_scope,
            "writer_count": self._writer_count,
            "min_free_bytes": self.min_free_bytes,
            "eviction_ratio": self.eviction_ratio,
            "used_bytes": self._total_bytes,
            "num_entries": len(self._lru),
            "write_stopped": self._write_stopped,
            # THE DISCRIMINATOR THE RECORD COULD NOT READ. On the boot
            # of record neither owner's numbers were ever logged, so "each
            # index is accurate over its own subset and the SUM is not" could
            # not be told apart from "one index undercounts". These three
            # carry it: ``used_bytes`` is what this owner indexes and can
            # reclaim, ``foreign_bytes`` what it measured in the directory and
            # cannot reclaim, ``directory_bytes`` their sum -- the number the
            # cap is enforced against.
            "foreign_bytes": self._enforced_foreign_bytes,
            "foreign_indexed_bytes": self._foreign_indexed_bytes,
            "foreign_indexed_entries": len(self._foreign_indexed),
            "staging_bytes": self._staging_bytes,
            "unreclaimable_bytes": self._unreclaimable_bytes_locked(),
            "directory_bytes": self._directory_bytes_locked(),
            "cap_refusals": self._cap_refusals,
            # SHOULD_FIX 7: a SECOND population. ``cap_refusals`` is "the cap
            # could not fund this page"; this is "the filesystem watermark
            # would be breached". The record's "min_free refusals 0" and the
            # cap's "0 refusals" read as one number and are two.
            "min_free_refusals": self._min_free_refusals,
            # Never report as deliverable what the
            # actuator cannot deliver. Pinned bytes are held by conversation
            # checkpoints and eviction skips them, so a capacity decision must
            # read reclaimable_bytes rather than used_bytes.
            "pinned_entries": self._pins.pinned_entries() if self._pins else 0,
            "pinned_bytes": self._pins.pinned_bytes() if self._pins else 0,
            # ROUND 2: the sibling's indexed pages come OUT of this. They are
            # in ``_lru`` so the cap sees them, and they are in
            # ``_foreign_indexed`` so eviction will not take them, which makes
            # them exactly as undeliverable as a pinned page (never
            # report as deliverable what the actuator cannot deliver).
            "reclaimable_bytes": max(
                0,
                self._total_bytes
                - self._foreign_indexed_bytes
                - (self._pins.pinned_bytes() if self._pins else 0)
                - _anc["hard_bytes"],   # L3ANCHOR-1102: a running/queued request's deepest anchor is as undeliverable as a pin
            ),
            # reconciliation: the overshoot the two accountings could
            # produce, reported rather than clamped away. It is 0 on this tree
            # because the evictor and the pin ledger now share ONE unit --
            # both charge `_allocated_size` -- but a non-zero value here means
            # they have diverged again, and a silent max(0, ...) would make an
            # incoherent ledger look like a full store.
            "accounting_overshoot_bytes": max(
                0,
                (self._pins.pinned_bytes() if self._pins else 0) - self._total_bytes,
            ),
        }

    def stats(self) -> dict:
        """Snapshot of the cap, the watermark, and current on-disk usage."""
        with self._lock:
            return self._stats_locked()

    def set_limits(
        self,
        *,
        max_size_bytes: Optional[int] = None,
        min_free_bytes: Optional[int] = None,
    ) -> dict:
        """Re-cap a live evictor. ``None`` leaves that limit unchanged.

        Growing only raises the ceiling: nothing is evicted and subsequent
        writes simply have more room. Shrinking evicts LRU victims inline --
        via the same ``_evict_locked`` path a write-time overflow uses, so the
        post-shrink target is ``max_size * eviction_ratio`` -- and returns once
        usage is back under the new cap. In-flight (reserved but uncommitted)
        writes are never evicted, so a shrink concurrent with a backup may
        legitimately land slightly above the target until those writes commit.

        Raising limits on an evictor that booted *unconfigured* switches
        eviction on. That evictor kept no LRU index (``reserve``/``touch`` were
        no-ops), so the index is seeded from disk here before the first
        eviction, exactly as ``__init__`` does.

        Non-owner ranks of a shared-key group record the new limits but stay
        inert: rank 0 owns the shared files and does all the evicting.
        """
        with self._lock:
            if max_size_bytes is not None:
                # Same directory-wide semantics as the boot-time cap.
                new_max = max(0, int(max_size_bytes))
                if self.max_size_scope == "shared" and self._writer_count > 1:
                    new_max //= self._writer_count
                self.max_size_bytes = new_max
            if min_free_bytes is not None:
                self.min_free_bytes = max(0, int(min_free_bytes))

            was_enabled = self._eviction_enabled
            self._eviction_configured = (
                self.max_size_bytes > 0 or self.min_free_bytes > 0
            )
            self._eviction_enabled = self._eviction_configured and (
                self._is_storage_owner
            )

            if not self._eviction_enabled:
                # Either the caller lifted the cap entirely (back to unbounded
                # storage) or this rank does not own the files. Nothing to evict.
                if was_enabled and not self._eviction_configured:
                    logger.info("HiCacheFile eviction disabled: storage is unbounded.")
                result = self._stats_locked()
                result["freed_bytes"] = 0
                return result

            self._clamp_max_size_to_fs()

            if not was_enabled and not self._lru:
                # Turning eviction on for the first time: adopt whatever this
                # rank already wrote while it was running unbounded.
                self._scan_existing_files()

            before = self._total_bytes
            if (
                self.max_size_bytes > 0
                and self._directory_bytes_locked() > self.max_size_bytes
            ):
                self._evict_locked(0)
            if self.min_free_bytes > 0:
                self._enforce_free_space_locked(0)
            else:
                # No watermark left to breach: drop any latched write stop so
                # stats() does not keep reporting a stop nothing can clear.
                self._write_stopped = False
            # Re-cap changed the watermark, so the watchdog's last verdict is
            # stale; let the next call probe instead of trusting its interval.
            self._last_free_probe = 0.0
            freed = before - self._total_bytes

            result = self._stats_locked()
            result["freed_bytes"] = freed

        logger.info(
            f"HiCacheFile eviction re-capped: cap={self.max_size_bytes} B, "
            f"min_free={self.min_free_bytes} B, freed={freed} B, "
            f"now {result['used_bytes']} B ({result['num_entries']} entries)"
        )
        return result

    @property
    def enabled(self) -> bool:
        """True when this rank actively evicts (configured AND storage owner)."""
        return self._eviction_enabled

    @property
    def configured(self) -> bool:
        """True when a cap or free-space watermark is set (on any rank)."""
        return self._eviction_configured

    @property
    def is_storage_owner(self) -> bool:
        """True when this rank owns (and may create/evict) the on-disk files."""
        return self._is_storage_owner

    def reserve(
        self,
        suffixed_key: str,
        value_bytes: int,
        key: str = "",
        *,
        owner_writes_whole_file: bool = True,
    ) -> bool:
        """Write-ahead ``R`` line, then :meth:`_reserve_impl`; ``A`` on refusal.

        Every write path (whole-file rename, canonical extents, QSA/mamba blobs)
        reserves before it touches the disk, so this one hook puts the intent
        in the journal before any file changes (store_journal.py, CRASH ORDER).
        """
        jn = getattr(self, "_journal", None)
        if jn is not None:
            jn.write("R", time.time(), int(value_bytes), suffixed_key)
        ok = self._reserve_impl(suffixed_key, value_bytes, key,
                                owner_writes_whole_file=owner_writes_whole_file)
        if not ok and jn is not None:
            jn.write("A", time.time(), 0, suffixed_key)
        return ok

    def reserve_many(self, keys: List[str], value_bytes: int, *, owner_writes_whole_file: bool = True) -> List[bool]:
        """:meth:`reserve` for the pages of one write, all of one width. Where all of them have room they are entered at once, the disk is asked for its free space once, and their ``R`` lines go in blocks,
        still before any file changes; where they have not, each is asked for alone, as ever.

        The lines have the time of the disk's clock, which goes in steps and is behind the other one: by that one a file of the same step was written before it was announced, and the next start, which sorts the
        lines by their time, took it for one that never landed."""
        if len(keys) < 2 or not self._enter_all(keys, int(value_bytes)):
            return [self.reserve(k, value_bytes, key=k, owner_writes_whole_file=owner_writes_whole_file) for k in keys]
        jn = getattr(self, "_journal", None)
        if jn is not None:
            jn.write_many("R", time.clock_gettime(CLOCK_REALTIME_COARSE), value_bytes, keys)
        return [True] * len(keys)

    def _enter_all(self, keys: List[str], value_bytes: int) -> bool:
        """The case of :meth:`_reserve_impl` in which nothing is refused and nothing has to go."""
        if not self._eviction_configured:
            return True
        if not self._is_storage_owner or not self.check_free_space():
            return False
        need = len(keys) * value_bytes
        with self._lock:
            if self._pot_unknown_locked():
                return False
            if self.max_size_bytes > 0:
                then = self._directory_bytes_locked() + need
                if then > self.max_size_bytes:
                    return False
                if self._evict_offpath and then > self._bg_evict_high_mark_locked():
                    self._kick_bg_evictor_locked()
            fs = self._fs_stats() if self.min_free_bytes > 0 else None
            if fs is not None and fs[1] - need < self.min_free_bytes:
                return False
            for k in keys:
                self._total_bytes += value_bytes - self._lru.pop(k, 0)
                self._lru[k] = value_bytes
            self._pending_writes.update(keys)
            self._pot_wrote = True
        return True

    def _reserve_impl(
        self,
        suffixed_key: str,
        value_bytes: int,
        key: str = "",
        *,
        owner_writes_whole_file: bool = True,
    ) -> bool:
        """Admit a new write of ``value_bytes``, evicting LRU victims as needed.

        On success the key is pre-reserved at MRU and flagged in-flight so a
        concurrent ``reserve`` won't evict it before the file is committed; the
        caller must then call ``commit`` (write landed) or ``abort`` (write
        failed). Returns ``False`` -- reserving nothing -- when the write is
        refused: the value is larger than the cap, there is no evictable space,
        the free-space watermark cannot be met, or this rank is not the storage
        owner AND the owner already writes every byte of this file. When
        eviction is not configured the write is always admitted.

        ``owner_writes_whole_file`` is the caller's answer to
        ``pdflip_store_gates.owner_write_covers_whole_file``. It defaults to True
        so a caller that does not know keeps the historical refusal, which is
        the safe direction: a duplicate write is lost cache, an admitted write
        the owner cannot account for is unbounded disk.
        """
        if not self._eviction_configured:
            return True  # unbounded storage: nothing to enforce
        if not self._is_storage_owner:
            if owner_writes_whole_file:
                logger.warning(
                    f"HiCacheFile rank {self._tp_rank} is not the shared-key storage "
                    f"owner and the owner writes this whole file; not caching new "
                    f"key {key} because file eviction is enabled."
                )
                return False
            # This rank holds bytes nobody else writes. Admitted, and
            # deliberately NOT indexed HERE: the LRU index for this directory
            # has one owner, and a second index over the same files is exactly
            # the twin bookkeeping F7 removes -- it would evict pages the owner
            # still counts. ``commit``/``abort``/``touch`` are already no-ops
            # on a non-owner, so nothing here needs unwinding.
            #
            # THE BYTES ARE STILL BOUNDED, just not at this instant: the
            # owner's scan filter is the GROUP's suffix set
            # (``HiCacheStorage._group_scan_suffixes``), so these files enter
            # its index and its cap at the next ``_scan_existing_files`` --
            # attach, or ``rescan`` on wake. The residual is STALENESS inside
            # one awake period, the same class the two groups' owners already
            # carry between them and with the same remedy; before that filter
            # existed the residual was unbounded growth, because no scan on any
            # rank ever named these suffixes.
            #
            # The free-space watermark still applies, because it is a statvfs
            # fact any process can read rather than a second index. Checked
            # without eviction: reclaiming space is the owner's act.
            if self.min_free_bytes > 0:
                fs = self._fs_stats()
                if fs is not None and (fs[1] - value_bytes) < self.min_free_bytes:
                    with self._lock:
                        self._min_free_refusals += 1
                    logger.warning(
                        f"HiCacheFile: filesystem hosting {self.file_path!r} "
                        f"would fall below min_free={self.min_free_bytes} B "
                        f"after writing {value_bytes} B; refusing {key}."
                    )
                    return False
            return True
        if self.max_size_bytes > 0 and value_bytes > self.max_size_bytes:
            logger.warning(
                f"HiCacheFile: value {value_bytes} B exceeds cap "
                f"{self.max_size_bytes} B; not caching {key}"
            )
            return False
        # Latched by the watchdog: refuse cheaply and silently (it already said
        # so, once and loudly) rather than warning per page. Advisory only --
        # the authoritative watermark check is _enforce_free_space_locked below,
        # under the lock, so a page that races the latch is still refused there.
        if not self.check_free_space():
            with self._lock:
                self._refused_since_stop += 1
                self._min_free_refusals += 1
            return False

        with self._lock:
            if self._pot_unknown_locked():
                return False
            # Cap-based eviction: evict, then bail if still over cap.
            # against the DIRECTORY's measured bytes, not this index's alone.
            if (
                self.max_size_bytes > 0
                and (self._directory_bytes_locked() + value_bytes)
                > self.max_size_bytes
            ):
                if (
                    self._unreclaimable_bytes_locked() + value_bytes
                ) > self.max_size_bytes:
                    # NOTHING THIS OWNER CAN EVICT WOULD FUND THIS WRITE: the
                    # bytes it cannot reclaim already exceed the cap on their
                    # own. Evicting its whole index would cost the cache and
                    # buy nothing, so refuse first and keep the pages.
                    return self._refuse_cap_unholdable_locked(value_bytes, key)
                if self._evict_offpath:
                    # Only what THIS write needs, down to the cap itself -- the rest of the way to cap x ratio is
                    # the background evictor's, off the thread the flush joins.
                    self._evict_locked(value_bytes,
                                       target=max(0, self.max_size_bytes - value_bytes))
                    self._kick_bg_evictor_locked()
                else:
                    self._evict_locked(value_bytes)
                if (self._directory_bytes_locked() + value_bytes) > self.max_size_bytes:
                    return self._refuse_cap_unholdable_locked(value_bytes, key)
            elif self._evict_offpath and self.max_size_bytes > 0 and (
                self._directory_bytes_locked() + value_bytes
            ) > self._bg_evict_high_mark_locked():
                # Past the midpoint between cap x ratio and the cap: start the background run early, so a write
                # rarely meets the cap at all.
                self._kick_bg_evictor_locked()
            # Free-space watermark.
            if self.min_free_bytes > 0 and not self._enforce_free_space_locked(
                value_bytes
            ):
                self._min_free_refusals += 1
                logger.warning(
                    f"HiCacheFile: filesystem hosting {self.file_path!r} "
                    f"would fall below min_free={self.min_free_bytes} B "
                    f"after writing {value_bytes} B; refusing {key} "
                    f"to avoid OOM/ENOSPC."
                )
                return False
            # Pre-reserve at MRU so a concurrent evict won't grab this slot.
            prev = self._lru.pop(suffixed_key, None)
            if prev is not None:
                self._total_bytes -= prev
            self._lru[suffixed_key] = value_bytes
            self._pending_writes.add(suffixed_key)
            self._total_bytes += value_bytes
            self._pot_wrote = True
        return True

    def _pot_unknown_locked(self) -> bool:
        """The stores share a limit, and nobody has looked yet what the others have: seconds behind a start (:meth:`join_pot`). Nothing is written on the chance that they leave some; the page waits in host RAM. Caller holds ``_lock``."""
        if self._pot is None or self._pot.known:
            return False
        self._kick_bg_evictor_locked()
        return True

    def room_for(self, nbytes: int) -> bool:
        """May so many bytes be written now: within the cap, and the filesystem keeps its ``min_free``? What has been named to go for it goes; nobody is looked for."""
        with self._lock:
            if self._pot_unknown_locked():
                return False
            if self.max_size_bytes > 0 and self._directory_bytes_locked() + nbytes > self.max_size_bytes:
                if self._unreclaimable_bytes_locked() + nbytes <= self.max_size_bytes:
                    self._evict_locked(nbytes, target=max(0, self.max_size_bytes - nbytes))
                if self._directory_bytes_locked() + nbytes > self.max_size_bytes:
                    return False
            fs = self._fs_stats() if self.min_free_bytes > 0 else None
            return fs is None or fs[1] - nbytes >= self.min_free_bytes

    def _refuse_cap_unholdable_locked(self, value_bytes: int, key: str) -> bool:
        """Refuse a write the cap cannot fund, BY NAME. Caller holds ``_lock``.

        The pre-fix refusal said "no evictable space" and was a bare
        ``logger.warning`` with nothing counted, so on the boot of record a
        zero could not be told apart from a log-level artefact -- and the
        record had to report "0 refusals" as UNPROVEN rather than as a fact.
        This names the arithmetic and increments a counter that ``stats()``
        reports, so the next reading of that zero is evidence.

        Returns False so it can be the caller's ``return`` expression: a
        refused page is a cache miss, never a raise. The rank-uniform STOP
        belongs at construction (``check_store_cap_fundable``), not here --
        raising on one rank's write path while its siblings write on is the
        disagreement §0 forbids.
        """
        self._cap_refusals += 1
        if self._pot is not None:                                        # (a look says who has rested longest by now)
            self._kick_bg_evictor_locked()
        now, (at, told) = time.monotonic(), self._cap_said
        if told and now - at < SAY_FULL_S:                               # (a line a page would bury all others)
            return False
        since, self._cap_said = self._cap_refusals - told, (now, self._cap_refusals)
        if self._pot is not None and self._unreclaimable_bytes_locked() + value_bytes <= self.max_size_bytes:
            logger.warning(
                f"HiCacheFile CAP-UNHOLDABLE: {since} file(s) not written{' since the last line like this' if told else ''}, {self._cap_refusals} in all, the last one {key} ({value_bytes} B): {self.file_path!r} holds "
                f"{self._directory_bytes_locked()} B of its {self.max_size_bytes} B, and whatever is there goes on or has just come. Nothing of that is taken away. What is new of a conversation stays in host RAM; once that has "
                f"given it up, or behind a restart, it is gone on with from where the disk has it, and the rest is computed again. The folder is looked through now, and who has rested longest gives his end. If this line keeps "
                f"coming, the limit is too small for the conversations in use: FLLIPER_L3_POT_GB."
            )
            return False
        logger.warning(
            f"HiCacheFile CAP-UNHOLDABLE: refusing {key} ({value_bytes} B), {since} file(s) since the last line like this -- "
            f"{self.file_path!r} holds {self._directory_bytes_locked()} B "
            f"against cap {self.max_size_bytes} B, of which "
            f"{self._total_bytes - self._foreign_indexed_bytes} B "
            f"({len(self._lru) - len(self._foreign_indexed)} entries) are this "
            f"owner's own writes and reclaimable, "
            f"{self._foreign_indexed_bytes} B ({len(self._foreign_indexed)} "
            f"entries) are the sibling group's pages under the shared #706 "
            f"suffix (indexed here, counted, NEVER unlinked here -- this store "
            f"is the handback carrier), {self._enforced_foreign_bytes} B carry "
            f"a suffix this group does not scan, and {self._staging_bytes} B "
            f"are staging/partial files. This is a cache miss, not an error; "
            f"refusal #{self._cap_refusals} on this evictor."
        )
        return False

    #: the shared L3 stem index (l3_index.L3Index) or None; set by the
    #: store after construction.  The evictor is the one bookkeeper of the
    #: disk store, so commit/evict/clear keep the table exact.
    l3_index = None

    def _write_ended(self, stem: str, written: bool) -> str:
        """FORMHP-POOL-REBUILD: which files this server has written since the free lists were last counted and right, and what becomes of
        one whose write had not ended when they were found damaged ("drop", "lock"). Not ``written``: it failed, or the file was there
        already -- another start's, or a sibling's. (The module is loaded with the scheduler; none in a process that has no lists.)"""
        note = getattr(sys.modules.get("flliper.srt.formhp_pool_rebuild"), "note_written", None)
        return note(self, stem, written) if note is not None else ""

    def commit(self, suffixed_key: str, written: bool = True) -> None:
        """Mark a reserved write as durably on disk (clears its in-flight flag).

        IN ONE STEP, under ``_lock``: the page goes on the list of what this
        server has written (``formhp_pool_rebuild.note_written``) and is no
        longer under way. Who takes back wrong pages asks for both. In between
        it was on the list and still under way: he was told to ask again, saw
        that its write had ended and asked no more, and the page stayed on the
        disk to be read.
        """
        with self._lock:
            way = self._write_ended(suffixed_key, written)
            if not way:
                self._enter_locked(suffixed_key)
        if way:
            self.abort(suffixed_key)
            self.drop_named([suffixed_key], lock=way == "lock")

    def _enter_locked(self, suffixed_key: str) -> None:
        """A file that has landed enters the journal, the index and the LRU. Caller holds ``_lock``.

        RECONCILE HERE, because ``reserve`` could only estimate. A reservation
        is taken before the file exists, so it charges the payload length --
        the only number available then. Once the write has landed the
        filesystem's own answer is available, and on a filesystem that
        allocates in blocks it is larger: a 64-byte page occupies 512 bytes on
        ZFS. Correcting at commit is what keeps ``_total_bytes`` in allocated
        units without making ``reserve`` stat a file that is not there yet.
        """
        # 28.09.: the page's journal line, from EVERY writing rank (a non-owner
        # returns below, and its pages are exactly what the owner's journal
        # read must learn about).
        _jst = None
        _jn = getattr(self, "_journal", None)
        if _jn is not None:
            try:
                _jst = os.stat(self._path_for_stem(suffixed_key))
                _jn.write("C", _jst.st_mtime, self._allocated_size(_jst), suffixed_key)
            except OSError:
                _jst = None
        _idx = getattr(self, "l3_index", None)
        if _idx is not None:
            try:
                _idx.add([suffixed_key])
            except Exception:  # noqa: BLE001 -- the index is an accelerator, never a gate
                pass
        self._pending_writes.discard(suffixed_key)
        if not self._eviction_enabled:
            return
        actual = None
        try:
            actual = self._allocated_size(
                _jst if _jst is not None else os.stat(self._path_for_stem(suffixed_key)))
        except OSError:
            pass  # gone or unreadable; keep the reservation's estimate
        if self._anchor_book is not None and ".mamba" in suffixed_key:
            _k = _ap_key(suffixed_key)
            if _k not in self._anchor_book:
                # anchorshare: a file the book never noted still counts against the quota. The note() the claim site makes comes only for chunk / turn-end CLAIMS
                # (``_l3anchor_note``); the anchors the write-behind copies from other arena paths (turn-end L2 chain, K15 save, H19, spill victims) arrive without a lineage: they
                # stay leaves of depth 0 (counted by the quota, invisible to the path cap) -- counted in adopted_commit and named for the first ones
                if self._anchor_book.adopt(_k, suffixed_key, time.time(), source="commit"):
                    _n = self._anchor_book.adopted_commit_n
                    if _n <= 8 or _n % 256 == 0:
                        try:
                            import sys as _sys

                            _w = _sys._getframe(2).f_code.co_name
                        except Exception:  # noqa: BLE001
                            _w = "?"
                        logger.info("L3ANCHOR ADOPT-COMMIT n=%d stem=%s writer=%s thread=%s (an anchor file the book never noted: counted by the quota, no lineage)", _n,
                                    suffixed_key, _w, threading.current_thread().name)
            self._anchor_book.bind_stem(_k, suffixed_key)
            self._anchor_book.touch(_k)
        if actual is not None:
            prev = self._lru.get(suffixed_key)
            if prev is not None and prev != actual:
                self._lru[suffixed_key] = actual
                self._total_bytes += actual - prev
        if self._anchor_book is not None and ".mamba" in suffixed_key and suffixed_key in self._lru:
            self._anchor_share_step_locked(suffixed_key)   # P0D Fix 2: the stepwise driver of the invariant

    def commit_many(self, pages: List[Tuple[str, bool, float, int]]) -> None:
        """:meth:`commit` for the pages of one write, whose files the writer has looked at: (key, ``written``, when that was, the bytes it occupies on the disk, -1 = it is gone again). Their ``C`` lines go in blocks,
        and index and LRU are entered once. A recurrent state has a book of its own and is entered alone."""
        if self._anchor_book is not None and any(".mamba" in p[0] for p in pages):
            for p in pages:
                self.commit(p[0], p[1])
            return
        jn, idx = getattr(self, "_journal", None), getattr(self, "l3_index", None)
        note = getattr(sys.modules.get("flliper.srt.formhp_pool_rebuild"), "note_written_many", None)
        # In one step. Whoever looks for what has to go (formhp_pool_rebuild.take_back) finds a page under way or on the list of what was written; whoever makes room finds none whose line does not stand yet.
        with self._lock:
            ways = note(self, [p[0] for p in pages if p[1]], [p[0] for p in pages if not p[1]]) if note is not None else {}
            right = [p for p in pages if p[0] not in ways] if ways else pages
            if jn is not None:
                jn.write_each("C", [(when, size, k) for k, _new, when, size in right if size >= 0])
            if idx is not None:
                try:
                    idx.add([p[0] for p in right])
                except Exception:  # noqa: BLE001 -- the index is an accelerator, never a gate
                    pass
            self._pending_writes.difference_update([p[0] for p in pages])
            for k, _new, _when, size in right if self._eviction_enabled else ():
                prev = self._lru.get(k)
                if prev is not None and prev != size and size >= 0:
                    self._lru[k] = size
                    self._total_bytes += size - prev
        for k, way in ways.items():
            self.abort(k)
            self.drop_named([k], lock=way == "lock")

    def owns(self, suffixed_key: str) -> bool:
        """S38 review (18.10.): does this owner already hold ``suffixed_key`` as ITS write -- indexed and not the
        sibling's, or reserved right now by a writer of this process? Asked BEFORE a ``reserve`` whose write may
        find the file complete already (status 2), so :meth:`adopt_foreign` never re-labels this owner's own
        page. Without eviction there is no index: True (nothing to re-label)."""
        if not self._eviction_enabled:
            return True
        with self._lock:
            return suffixed_key in self._pending_writes or (
                suffixed_key in self._lru and suffixed_key not in self._foreign_indexed)

    def adopt_foreign(self, suffixed_key: str) -> None:
        """S38 review (18.10., S36 risk 4): resolve a reservation whose write found the file ALREADY COMPLETE,
        written by ANOTHER writer -- in Weg 2 the sibling group's L3 write-behind over the same shared arenas
        (S36: the write-behind no longer holds still, so P-PP0 and D-TP0 walk the same COMPLETE census at the same
        time and the second writer of a page gets status 2). Committing that as OWN gave the page two owners, each
        free to unlink it -- the MUST_FIX 4 rule ("an indexed entry this owner did not write is COUNTED and
        never UNLINKED") broken for every such page. Here it is indexed exactly as the wake's journal apply would
        index the sibling's C line: counted against the cap, never unlinked by this owner. Journal: ``A`` (this
        owner wrote nothing)."""
        self._write_ended(suffixed_key, False)
        jn = getattr(self, "_journal", None)
        if jn is not None:
            jn.write("A", time.time(), 0, suffixed_key)
        if not self._eviction_enabled:
            return
        actual = None
        try:
            actual = self._allocated_size(os.stat(self._path_for_stem(suffixed_key)))
        except OSError:
            pass
        with self._lock:
            self._pending_writes.discard(suffixed_key)
            cur = self._lru.get(suffixed_key)
            if actual is None:
                # gone again (the owner evicted it meanwhile): nothing to count, nothing of ours to keep
                if cur is not None:
                    del self._lru[suffixed_key]
                    self._total_bytes -= cur
                    if suffixed_key in self._foreign_indexed:
                        self._foreign_indexed.discard(suffixed_key)
                        self._foreign_indexed_bytes -= cur
                return
            if cur is None:
                self._lru[suffixed_key] = actual
                self._total_bytes += actual
            elif cur != actual:
                self._lru[suffixed_key] = actual
                self._total_bytes += actual - cur
                if suffixed_key in self._foreign_indexed:
                    self._foreign_indexed_bytes += actual - cur
            if suffixed_key not in self._foreign_indexed:
                self._foreign_indexed.add(suffixed_key)
                self._foreign_indexed_bytes += actual

    def abort(self, suffixed_key: str) -> None:
        """Release a reservation whose write failed: drop it and refund the bytes."""
        self._write_ended(suffixed_key, False)
        if getattr(self, "_journal", None) is not None:
            self._journal.write("A", time.time(), 0, suffixed_key)
        if not self._eviction_enabled:
            return
        with self._lock:
            cur = self._lru.pop(suffixed_key, None)
            self._pending_writes.discard(suffixed_key)
            if cur is not None:
                self._total_bytes -= cur

    def touch(self, suffixed_key: str, tensor_path: str, mtime: bool = True) -> None:
        """Mark key as MRU, adopting an untracked on-disk file if needed.

        ``mtime=False`` skips the utime: the batched reader already
        bumped the inode through its open fd, and a second syscall here would
        be a second GIL hand-off per page for nothing.
        """
        self.touch_many([(suffixed_key, tensor_path)], mtime=mtime)

    def touch_many(self, pages, mtime: bool = True) -> None:
        """:meth:`touch` for the pages of one read, ``[(suffixed key, path), ..]``, in their order: their journal lines go in blocks and the LRU is walked under one lock. (A page alone cost the reader's thread a
        write and with it the interpreter's lock.) Path None: whoever calls has bumped the file already, and it is looked up where the LRU does not know the page."""
        pages = list(pages)
        self._journal_touch_many([k for k, _p in pages])
        if not self._eviction_enabled:
            return
        for k, p in pages:
            if self._anchor_book is not None and ".mamba" in k:
                self._anchor_book.touch(_ap_key(k))   # a read hit: the path is live again
            if mtime:
                self._touch_mtime(p)
        with self._lock:
            untracked = [(k, p) for k, p in pages if k not in self._lru]
        # Untracked files: stat without holding the lock. Charged at their
        # ALLOCATED cost like every other entry -- adopting one at apparent
        # length would reintroduce the undercount one file at a time.
        sizes = {}
        for k, p in untracked:
            try:
                sizes[k] = self._allocated_size(os.stat(p or self._path_for_stem(k)))
            except OSError:
                continue
        with self._lock:
            for k, _p in pages:
                if k in self._lru:
                    self._lru.move_to_end(k, last=True)
                elif k in sizes:
                    self._lru[k] = sizes[k]
                    self._total_bytes += sizes[k]

    def _journal_touch(self, suffixed_key: str) -> None:
        self._journal_touch_many([suffixed_key])

    def _journal_touch_many(self, suffixed_keys) -> None:
        """L3-READ-RECENCY-1014: a read hit as a ``T`` journal line, so the
        storage OWNER (it rebuilds its LRU from journal lines at wake and never
        walks st_mtime since the 28.09. journal index) sees the SIBLING's reads.
        NF h13: D's owner reclaimed 7.5 GB oldest-first while the
        prefix P had read (124928 tokens of a vision session D
        serves from its device) still stood at its write time -- P's probe
         found 88 leading pages instead of 196. At most one line per
        page and writer per FLLIPER_HICACHE_L3_JOURNAL_TOUCH_S. Never raises."""
        jn = getattr(self, "_journal", None)
        if jn is None:
            return
        try:
            if not envs.FLLIPER_HICACHE_L3_JOURNAL_TOUCH.get():
                return
            now = time.time()
            seen = self.__dict__.get("_journal_touched")
            if seen is None:
                seen = self.__dict__["_journal_touched"] = OrderedDict()
            rest = float(envs.FLLIPER_HICACHE_L3_JOURNAL_TOUCH_S.get())
            since = now - rest
            due = [key for key in dict.fromkeys(suffixed_keys) if seen.get(key, float("-inf")) <= since]
            for key in due:
                seen[key] = now
                seen.move_to_end(key, last=True)
            while len(seen) > 65536:
                seen.popitem(last=False)
            jn.write_many("T", now, 0, due)
        except Exception:  # noqa: BLE001 -- a recency line is never a reason to fail a read
            return

    def _touch_mtime(self, tensor_path: str) -> None:
        """Record the recency where the SIBLING owner can read it (N2).

        The LRU order above lives in one process's memory. Under Weg 2 two
        eviction owners share one directory -- one per group -- and each
        rebuilds its order from ``st_mtime`` when it wakes. A touch that never
        reaches the inode is therefore invisible to the other owner, and the
        page this group just served is exactly the one the sibling sees as
        oldest and evicts first: the carrier discards the hottest prefix it
        has. One ``utime`` per read hit buys the two owners a shared, physical
        recency fact instead of a protocol between them.

        Best-effort: a missing or read-only file is not a reason to fail a
        read. The in-memory order still applies for THIS owner either way.
        """
        if self.keep_times:
            return
        try:
            os.utime(tensor_path, None)
        except OSError:
            pass

    def clear(self, left_bytes: int = 0) -> None:
        """Reset all bookkeeping after the backend has removed the files. ``left_bytes``: what lies in the folder and is not the store's (it stays there, and it still counts against the cap)."""
        # NF review 2/3: a transient walk hold (the backend took a "clear" hold before its removal, released here);
        # the sleep hold stays -- a clear during dormancy must not wake the sleeping owner's evictor
        self.pause_background_eviction(reason="walk")
        try:
            self._clear_impl(left_bytes)
        finally:
            self.resume_background_eviction(reason="walk")
            self.resume_background_eviction(reason="clear")  # the backend's hold, taken before its removal

    def _clear_impl(self, left_bytes: int = 0) -> None:
        with self._lock:
            self._lru.clear()
            self._old_stems.clear()
            self.kept.clear()
            self._pending_writes.clear()
            self._total_bytes = 0
            # The backend removed every file of the store, a sibling
            # owner's included, so every measured term is stale too.
            self._enforced_foreign_bytes = max(0, int(left_bytes))
            self._foreign_indexed.clear()
            self._foreign_indexed_bytes = 0
            self._staging_bytes = 0
            self._scan_census = dict(_EMPTY_CENSUS)
            if self._anchor_book is not None:   # L3ANCHOR-1102: every anchor file is gone, so is its lineage (and its journal)
                self._anchor_book.clear()
        # the backend's clear removed the journals too
        if self._journal is not None:
            self._journal.reopen()
        if self._journal_reader is not None:
            self._journal_reader.mark()

    def _fs_stats(self) -> Optional[tuple]:
        """(total, available) bytes for the filesystem; None if unavailable."""
        try:
            st = os.statvfs(self.file_path)
        except (OSError, AttributeError):
            return None
        frsize = st.f_frsize or st.f_bsize or 4096
        total = st.f_blocks * frsize
        free = st.f_bavail * frsize
        return total, free

    def _enforce_free_space_locked(self, value_bytes: int) -> bool:
        """Evict until writing value_bytes still leaves min_free_bytes free.
        Caller holds _lock. Returns False if the write can't be satisfied."""
        if self.min_free_bytes <= 0:
            return True
        fs = self._fs_stats()
        if fs is None:
            return True  # cannot probe -> permissive, fall back to OS errors
        # tmpfs frees space on unlink, so credit reclaimed bytes back to the
        # estimate rather than re-probing statvfs on every eviction.
        free = fs[1]
        self._evict_while(
            lambda reclaimed: (free + reclaimed) - value_bytes < self.min_free_bytes,
            why="min_free",
        )
        # Re-probe: external writers may have changed free space meanwhile.
        fs = self._fs_stats()
        if fs is None:
            return True
        enough = fs[1] - value_bytes >= self.min_free_bytes
        if not enough and self._pot is not None:                         # (all that was named has gone, or goes on: who else may go says another look)
            self._kick_bg_evictor_locked()
        return enough

    def check_free_space(self, force: bool = False) -> bool:
        """Watchdog: police free space outside the write path. Returns writable.

        ``min_free_space`` used to be consulted only while admitting a write,
        so a filesystem that filled up (whether from this cache or from anything
        else sharing it) was never noticed while the backend sat idle, and the
        eventual notice was one ``warning`` per refused page. This probes
        ``statvfs`` at most every few seconds, tries to buy the space back by
        evicting this rank's own pages, and if that fails logs ONE error and
        latches writes off -- upstream then sees plain cache misses instead of a
        filling disk. The latch releases once free space recovers with margin.

        The latch is an advisory fast path, not the authority: ``reserve`` still
        runs ``_enforce_free_space_locked`` under the lock for every admitted
        page, so a page that races a latch being set is refused there anyway.
        The lock is dropped across the ``statvfs`` probe so a slow filesystem
        cannot block writers.
        """
        if self.min_free_bytes <= 0 or not self._eviction_enabled:
            return True
        with self._lock:
            now = time.monotonic()
            if (
                not force
                and (now - self._last_free_probe) < _FREE_SPACE_PROBE_INTERVAL_S
            ):
                return not self._write_stopped
            self._last_free_probe = now

        fs = self._fs_stats()
        if fs is None:
            # Cannot probe: leave the latch as it is.
            with self._lock:
                return not self._write_stopped
        free = fs[1]

        if free >= self.min_free_bytes:
            with self._lock:
                self._release_write_stop_locked(free)
                # Inside the hysteresis band (above min_free, below the recovery
                # margin) the latch is still set and writes stay refused.
                return not self._write_stopped

        # Below the watermark: first try to buy the space back from our own LRU.
        with self._lock:
            self._enforce_free_space_locked(0)
            fs = self._fs_stats()
            free = fs[1] if fs is not None else free
            if free >= self.min_free_bytes:
                self._release_write_stop_locked(free)
                return True
            if not self._write_stopped:
                self._write_stopped = True
                self._refused_since_stop = 0
                logger.error(
                    f"HiCacheFile STOPPING WRITES: the filesystem hosting "
                    f"{self.file_path!r} has {free} B free, below min_free="
                    f"{self.min_free_bytes} B, and evicting this rank's "
                    f"{len(self._lru)} cached pages ({self._total_bytes} B) did "
                    f"not recover it. New pages will be a cache miss instead of "
                    f"filling the disk. Free space on that filesystem, or lower "
                    f"max_size / min_free_space."
                )
        return False

    def _release_write_stop_locked(self, free: int) -> None:
        """Clear a latched write stop once free space recovered with margin."""
        if not self._write_stopped:
            return
        if free < self.min_free_bytes * _FREE_SPACE_RECOVERY_FACTOR:
            return
        refused = self._refused_since_stop
        self._write_stopped = False
        self._refused_since_stop = 0
        logger.warning(
            f"HiCacheFile resuming writes: {free} B free on the filesystem "
            f"hosting {self.file_path!r} is back above min_free="
            f"{self.min_free_bytes} B ({refused} pages were missed while stopped)."
        )

    def _iter_existing_flat(self) -> Iterable[Tuple[str, os.stat_result]]:
        """(stem, stat) for every ``.bin`` directly in the storage directory."""
        try:
            names = os.listdir(self.file_path)
        except FileNotFoundError:
            return
        for fn in names:
            if not fn.endswith(".bin"):
                continue
            try:
                st = os.stat(os.path.join(self.file_path, fn))
            except OSError:
                continue
            yield fn[:-4], st

    def _scan_existing_files(self) -> None:
        """Seed LRU index from disk on startup (oldest mtime first).

        Ordered by ``st_mtime`` deliberately: under Weg 2 two eviction owners
        (one per group) rebuild this index over ONE directory at different
        times, and mtime is the only recency fact they both can read. That is
        also why ``touch`` writes it (see there).

        The filter accepts EVERY suffix this index is responsible for -- see
        ``_scan_suffixes``, which is the GROUP's set wherever one rank evicts
        for the group. The denominators of what was seen versus indexed are
        recorded so the coverage gate has a population to report, rather than a
        bare count.
        """
        self._install_census(self._census_existing_files())

    def _census_existing_files(self) -> List[Tuple[float, str, int]]:
        """Walk the directory, record the census, return the sorted entries.

        SPLIT FROM THE INSTALL so a rank that must GRADE the directory need not
        INDEX it. Every rank of a shared-key group grades W8b (one census, one
        verdict, they refuse together); only the elected owner installs an
        index, because a second index over one directory is exactly the twin
        bookkeeping F7 removes.
        """
        # 28.09.: where every other journal ends NOW -- lines appended during
        # the walk are read again at the next wake, and applying them twice is
        # a no-op (a known stem is not re-counted, an unlinked one is gone).
        if getattr(self, "_journal_reader", None) is not None:
            self._journal_reader.mark()
        collect = getattr(self, "_journal_collect", None)
        entries: List[Tuple[float, str, int]] = []
        good: List[Tuple[float, str, int]] = []
        seen_bytes = 0
        seen_entries = 0
        inherited_bytes = 0
        inherited_entries = 0
        strange_bytes = strange_entries = 0
        persistent, mine = self._l3p_persistent(), {i for x in self._scan_suffixes for i in _l3_rule.identities(x)}
        _t0 = time.monotonic()
        for stem, st in self._iter_existing():
            size = self._allocated_size(st)
            seen_bytes += size
            seen_entries += 1
            if collect is not None:
                collect.append((st.st_mtime, stem, size))
            # Only files this index is responsible for.
            if not self._scan_suffixes or not stem.endswith(self._scan_suffixes):
                if (persistent and self._l3_inherited_suffixes
                        and st.st_mtime < self._l3_epoch
                        and stem.endswith(self._l3_inherited_suffixes)):
                    inherited_bytes += size
                    inherited_entries += 1
                elif persistent and mine and not mine.intersection(_l3_rule.identities(stem)):
                    strange_bytes += size
                    strange_entries += 1
                continue
            (good if self._good_tails and stem.endswith(self._good_tails) else entries).append((st.st_mtime, stem, size))
        if self._good_tails:
            self._take_in_good(good, entries)
        entries.sort(key=lambda e: e[0])  # oldest first
        indexed_bytes = sum(size for _, _, size in entries)
        foreign_bytes = max(0, seen_bytes - indexed_bytes)
        staging_bytes = self._census_staging_bytes()
        self._scan_census = {
            "indexed_bytes": indexed_bytes,
            "seen_bytes": seen_bytes,
            "indexed_entries": len(entries),
            "seen_entries": seen_entries,
            "fraction": (indexed_bytes / seen_bytes) if seen_bytes > 0 else 1.0,
            "foreign_bytes": foreign_bytes,
            # Filled by ``_install_census``: only the installer knows which of
            # these entries this owner already knew about.
            "foreign_indexed_bytes": 0,
            "staging_bytes": staging_bytes,
            "inherited_bytes": inherited_bytes,
            "inherited_entries": inherited_entries,
            # (their names carry another identity than this server's, or none: somebody has put them here. They stay, and count against the cap)
            "strange_bytes": strange_bytes,
            "strange_entries": strange_entries,
            "walk_s": round(time.monotonic() - _t0, 3),
        }
        self._staging_bytes = staging_bytes
        # MEASURED ALWAYS, ENFORCED ONLY WHERE ONE OWNER ANSWERS FOR THE
        # WHOLE DIRECTORY. Under shared keys F7 elects exactly one evictor per
        # group and ``writer_count`` is 1, so an unindexed file is a sibling
        # GROUP's and the operator's single cap must cover it. Where every rank
        # writes its own suffixed files the cap is already divided by
        # ``writer_count`` and the other ranks' files are their own budget, not
        # this one's -- charging them here would refuse every write on the
        # default, non-Weg-2 path, which is the regression this gate prevents.
        self._enforced_foreign_bytes = (
            foreign_bytes if self._writes_shared_keys else 0
        )
        return entries

    def _pinned(self, stem: str) -> bool:
        """Kept by a checkpoint: under the page's name here, or the one its file had when the checkpoint was made."""
        return self._pins is not None and (self._pins.is_pinned(stem) or (stem in self.kept and self._pins.is_pinned(self.file_name(stem))))

    def file_name(self, stem: str) -> str:
        """The name of the file that holds a page, by the page's name here."""
        return self.kept.get(stem, stem)

    def indexed_name(self, name: str) -> str:
        """The other way round, for a name off the disk or out of a journal."""
        today = self._name_of_today(name)
        return today if today is not None and self.kept.get(today) == name else name

    def _name_of_today(self, name: str) -> Optional[str]:
        """The page's name of today, for a file of an earlier rule whose pages are still right; None for every other."""
        if self._good_tails and name.endswith(self._good_tails):
            for tail, today in self._good.items():
                if name.endswith(tail):
                    return name[: len(name) - len(tail)] + today
        return None

    def _take_in_good(self, good: List[Tuple[float, str, int]], entries: List[Tuple[float, str, int]]) -> None:
        """A census found ``good``, files of an earlier rule whose pages are still right: each goes into ``entries`` by its page's name of today -- or, where a file of the present rule holds the page as well, by
        its own: nobody reads it any more."""
        have = {e[1] for e in entries}
        kept: Dict[str, str] = {}
        for mtime, name, size in good:
            today = self._name_of_today(name)
            if today is None or today in have:
                entries.append((mtime, name, size))
            else:
                entries.append((mtime, today, size))
                kept[today] = name
        self.kept.update(kept)
        for today in [k for k in self.kept if k not in kept]:
            self.kept.pop(today, None)

    def let_go(self, stem: str) -> None:
        """A page whose file is of an earlier rule goes by its name of today alone from here on: it is about to be written anew. If the old file is there after all, it is one of those nobody reads (counted,
        the first to go)."""
        name = self.kept.pop(stem, None)
        if name is None or not self._eviction_enabled:
            return
        try:
            size = self._allocated_size(os.stat(self._path_for_stem(name)))
        except OSError:
            size = None
        with self._lock:
            if stem not in self._pending_writes:                             # (a reservation has taken the old size out already)
                self._total_bytes -= self._lru.pop(stem, 0)
            if size is not None and name not in self._lru:
                self._lru[name] = size
                self._lru.move_to_end(name, last=False)
                self._total_bytes += size
                self._old_stems[name] = None

    def _is_old(self, stem: str) -> bool:
        """A file named under an earlier rule for its content (``old_suffixes``)."""
        return bool(self._old_suffixes) and stem.endswith(self._old_suffixes) and not stem.endswith(self._new_suffixes)

    def _evict_old_locked(self) -> Tuple[Optional[str], int]:
        """Take ONE file under an earlier rule, the oldest that can go, through the one eviction step. ``(None, 0)`` = none can: the caller goes on with its own order. An
        index page waits for its K/V page and leaves with it (the pair rule), a pinned one stays: passed over, to the back. Caller holds ``_lock``."""
        for _ in range(min(256, len(self._old_stems))):
            stem = next(iter(self._old_stems))
            if stem not in self._lru:
                del self._old_stems[stem]
                continue
            if self._anchor_present_locked(stem):
                outcome, freed = self._evict_one_lru_locked(only_stem=stem)
                if outcome != "skipped":
                    return outcome, freed
            self._old_stems.move_to_end(stem)
        return None, 0

    def _census_staging_bytes(self) -> int:
        """Allocated bytes of the backend's staging/partial files, or 0.

        SHOULD_FIX 8. Same unit as everything else here (``_allocated_size``),
        and 0 on any store that injects no ``iter_staging`` -- which is every
        store that did not have this component in the first place.
        """
        if self._iter_staging is None:
            return 0
        total = 0
        try:
            for st in self._iter_staging():
                total += self._allocated_size(st)
        except OSError as e:
            logger.warning(
                f"HiCacheFile: staging census over {self.file_path!r} failed "
                f"({e}); the cap is enforced without that component this round."
            )
            return 0
        return total

    def _install_census(
        self,
        entries: List[Tuple[float, str, int]],
        own_known: Optional[Set[str]] = None,
    ) -> None:
        """Seed the LRU index from a census, oldest first.

        ``own_known`` is the provenance answer, and it is the whole of
        MUST_FIX 4. ``None`` means ADOPT EVERYTHING -- the attach case, where
        there is no live sibling to have written anything and adopting is
        exactly the pre-change behaviour of every single-owner store ("adopt
        whatever this rank already wrote while it was running unbounded"). A
        SET means this owner already had an index: every stem in it was either
        adopted at attach or written by this process, so a stem the walk found
        that is NOT in it appeared in the directory since, without this owner
        writing it -- i.e. it is the sibling group's, under the shared
        suffix. Those are counted against the cap and marked unevictable.

        The rule is a MEASUREMENT of what this process did, not a protocol: no
        lease, no ownership record on disk, nothing a sibling could contradict.
        """
        adopt_all = own_known is None
        if self._old_suffixes:
            entries = sorted(entries, key=lambda e: not self._is_old(e[1]))      # (stable: each half stays oldest first)
        for _, stem, size in entries:
            self._lru[stem] = size
            self._total_bytes += size
            if self._is_old(stem):
                self._old_stems[stem] = None
            if not adopt_all and stem not in own_known:
                self._foreign_indexed.add(stem)
                self._foreign_indexed_bytes += size
        if isinstance(getattr(self, "_scan_census", None), dict):
            self._scan_census["foreign_indexed_bytes"] = self._foreign_indexed_bytes

    def _check_index_coverage(self) -> None:
        """Grade W8b against the census this evictor just took.

        DELIBERATELY LEFT GRADING THE INDEX, not the bounded term. The
        two were the same number before the directory term existed, and it is
        tempting to re-point the gate now that an unindexed file is under the
        cap: W8b's own sentence ("the rest of the store is outside every bound
        this process can apply") is no longer true of it. Re-pointing was
        written, run, and REVERTED -- it turns three deliberate launch refusals
        (``test_pdflip_s5_store_carrier.py``: a blind index, a blind store graded
        by every rank, the wake grading) into runtime degradation, and the
        83.7 %-invisible defect W8b exists for would then present as an owner
        that can reclaim almost nothing, i.e. as a carrier that moves nothing,
        which is exactly the failure it was built to make loud.

        THE COST IS REAL AND OWED, not hidden: an owner attaching to a WARM
        directory whose files are all a sibling GROUP's grades 0 % here and
        raises on a store nothing is wrong with. It never fired on the boot of
        record only because that store was cold (``existing=0 B (0 entries)``
        on both groups), i.e. the gate had a zero denominator, and the tag is
        per-boot today. Pinned by
        ``test_pdflip_store_cap_1295.py::test_a_warm_two_owner_store_is_refused_today``
        so the day the retention tier is reused, the refusal is a known
        decision and not a new mystery.
        """
        census = self.index_coverage()
        # L3P: a persistent store of this identity holds the OTHER group's
        # private-suffix pages from earlier boots. They are not a blind scan
        # filter (the defect W8b exists for) -- they are inherited, owned and
        # evicted by that group's own owner. Graded outside the denominator
        # and named, so the 83.7 %-blind defect on THIS boot's writes is still
        # caught at the wake re-scan. The same goes for files that cannot be this
        # server's, for their names carry another identity or none: no start
        # removes them any more, and one that refused to begin beside them would
        # leave whoever has put them there without a way.
        out_b = out_n = 0
        for kind, what in (("inherited", "inherited file(s) (%d B) a previous boot of this identity left under a suffix this group does not scan"),
                           ("strange", "file(s) (%d B) that are somebody else's, for their names carry another identity than this server's or none: nobody reads them, and they stay until somebody takes them away")):
            b, n = int(census.get(f"{kind}_bytes", 0) or 0), int(census.get(f"{kind}_entries", 0) or 0)
            if n:
                out_b, out_n = out_b + b, out_n + n
                logger.info("L3-PERSIST W8b graded without %d " + what + " (store %s; seen %d B / %d files, indexed %d B / %d files)",
                            n, b, self.file_path, census["seen_bytes"], census["seen_entries"], census["indexed_bytes"], census["indexed_entries"])
        check_index_coverage(
            store_path=self.file_path,
            indexed_bytes=census["indexed_bytes"],
            seen_bytes=census["seen_bytes"] - out_b,
            indexed_entries=census["indexed_entries"],
            seen_entries=census["seen_entries"] - out_n,
        )

    def _l3p_persistent(self) -> bool:
        """L3P: is this a persistent store the launcher proved (identity file
        present, switch not off)?"""
        raw = (os.environ.get("FLLIPER_PDFLIP_L3_PERSIST", "") or "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return os.path.isfile(os.path.join(self.file_path, "L3_IDENTITY.json"))

    def index_coverage(self) -> dict:
        """How much of the directory this evictor's byte cap actually bounds.

        Always carries BOTH denominators (bytes and entries seen), because the
        indexed count alone reads as a full store no matter how small the
        fraction it covers -- which is exactly how the 83.7 %-invisible defect
        stayed latent.

        DENOMINATOR NOTE: on a non-owner of a shared-key group this reports the
        census that graded W8b -- the group's population over the whole
        directory -- with NO index behind it. ``indexed_bytes`` there is what
        the group's elected owner bounds, not what this rank bounds; this rank
        bounds nothing (see ``enabled``).
        """
        return dict(getattr(self, "_scan_census", None) or _EMPTY_CENSUS)

    def rescan(self) -> dict:
        """Rebuild the index from the directory as it is NOW (wake path).

        Weg 2's two eviction owners (P0 and D0) never run concurrently -- a
        sleeping group performs no writes and eviction is triggered on write --
        so the hazard between them is not a race but STALENESS: an index built
        once at boot is wrong after hours of the sibling's writes, and the
        owner would evict against numbers that no longer describe the disk.
        Each owner therefore re-scans when it wakes, and since both order by
        ``st_mtime`` their eviction choices converge on one physical fact. No
        cross-process protocol and no second bookkeeping.

        In-flight writes are preserved: a reservation belongs to this process
        and is not on disk yet, so re-reading the directory must not drop it.

        MUST_FIX 5 -- THE WALK DOES NOT HOLD ``_lock``. It walks the whole
        store (``os.scandir`` + ``os.stat`` per file; 655,982 files at the
        teardown of boot weg2sb5h, and ~6.4 s INFERRED at that size from the
        flat-directory rate of 11.7 M entries in 114 s -- an inference,
        not a measurement of this sharded walk), 16 times per group by that
        boot's ``PDFLIP-DORMANT cleared`` count. ``_lock`` gates ``reserve``,
        ``commit``, ``abort``, ``touch`` and ``stats``, so holding it across
        the walk stalls every store write for the duration, on a tree that
        already has a ``front_pyspy_FLIP-STALL`` artifact. The lock is now
        taken twice, briefly: once to snapshot what this owner knows, once to
        install. Nothing else in this class touches the directory listing, and
        the sibling group is asleep, so the walk needs no exclusion.

        A key that appears in ``_lru`` DURING the walk is one this process
        reserved while the walk ran; the walk could not have seen its file, so
        it is carried over explicitly rather than dropped. A key that was there
        BEFORE the walk and is not in the census is genuinely gone.

        NO DEADLINE, DELIBERATELY. A timeout would make the verdict this census
        feeds (W8b) depend on wall clock, so one rank could refuse the wake on
        a slow walk while its sibling completed and woke on -- the disagreement
        the escalation exists to prevent. The cost is PRICED (elapsed ms in the
        caller's line, and a warning above ``_RESCAN_SLOW_S``), not bounded.
        """
        if not self._eviction_enabled:
            return self.index_coverage()
        # NF review 2: no background unlink between the snapshot/read_delta and the install -- the walk and the
        # journal read run without _lock, and a file the walk saw and the evictor then removed would come back as
        # a phantom entry (presence says "there", prefetch hits ENOENT, _total_bytes too high -> over-eviction).
        self.pause_background_eviction(reason="walk")
        try:
            return self._rescan_impl()
        finally:
            # the wake rescan is the one place the sleep hold ends (NF review 3 A), after the install.
            # NF review 4 (1): it ends here even when _rescan_impl raises -- accepted, because a failed wake rescan
            # stops the group anyway (W4 PdFlipWakeRefused via the C15 ok-bit), so no dormant owner is left evicting.
            self.resume_background_eviction(reason="dormant")
            self.resume_background_eviction(reason="walk")

    def _rescan_impl(self) -> dict:
        t0 = time.monotonic()
        if self._journal_reader is not None and _sj.enabled():
            recs, nbytes = self._journal_reader.read_delta()
            for note in self._journal_reader.notes:
                logger.warning(f"HiCacheFile journal: {note} -- followed from where it is now; "
                               f"an entry whose file is gone is struck at its next ENOENT")
            return self._journal_apply(recs, nbytes, t0)
        with self._lock:
            # Adopted at attach, or written by this process: this owner's.
            own_known = set(self._lru) - self._foreign_indexed
            before_walk = set(self._lru)
            lru_sizes = dict(self._lru)
        entries = self._census_existing_files()
        walk_s = time.monotonic() - t0
        with self._lock:
            carried = {
                k: self._lru.get(k, lru_sizes.get(k, 0))
                for k in (set(self._lru) - before_walk) | set(self._pending_writes)
            }
            self._lru.clear()
            self._total_bytes = 0
            self._foreign_indexed.clear()
            self._foreign_indexed_bytes = 0
            self._install_census(entries, own_known=own_known)
            for key, size in carried.items():
                if key not in self._lru:
                    self._lru[key] = size
                    self._total_bytes += size
            census = self.index_coverage()
        if walk_s > _RESCAN_SLOW_S:
            logger.warning(
                f"HiCacheFile RESCAN-SLOW: walking {self.file_path!r} took "
                f"{walk_s * 1000:.0f} ms for {census.get('seen_entries', 0)} "
                f"files (instrument: os.scandir + os.stat per file, no lock "
                f"held). This is wake latency, not a store-write stall; it "
                f"grows with the store and is not bounded here."
            )
        # W8b, graded where the number exists. In ``__init__`` this store may
        # be COLD -- Weg 2's first boot sees an empty directory, and coverage
        # over zero bytes is 1.0 by definition, a gate with no denominator.
        # The wake is the populated moment: the sibling group's whole awake
        # phase has landed in this directory since this index was built, and
        # this is the scan that has to see it. Same one definition, called
        # again where the number is born.
        if self._writes_shared_keys:
            self._check_index_coverage()
        logger.info(
            f"HiCacheFile eviction index re-scanned at wake: "
            f"{census['indexed_entries']} of {census['seen_entries']} files, "
            f"{census['indexed_bytes']} of {census['seen_bytes']} B "
            f"({census['fraction']:.1%}) under the cap."
        )
        return census

    def _journal_apply(self, records, nbytes: int, t0: float) -> dict:
        """The wake's index update from the other writers' journal lines.

        Same classification as the walk: a new stem under this group's suffixes
        is indexed as the sibling's (counted, never unlinked -- this owner did
        not write it, else it would already be indexed); any other stem is a
        directory byte this index does not cover. An ``E`` removes. A line that
        names a page whose file is gone is harmless: the index only ever COUNTS
        and UNLINKS (FileNotFoundError is a drop), the read path never asks it.
        """
        added = removed = touched = 0
        with self._lock:
            c = dict(getattr(self, "_scan_census", None) or _EMPTY_CENSUS)
            for _t, op, size, stem in records:
                stem = self.indexed_name(stem)
                if op == "T":
                    # L3-READ-RECENCY-1014: the sibling READ this page -- newest end of the LRU
                    if stem in self._lru and stem not in self._pending_writes:
                        self._lru.move_to_end(stem, last=True)
                        touched += 1
                    continue
                if op not in ("C", "E"):
                    continue  # R/A: intents, resolved by their C/A (or at the next load)
                indexed = (not self._scan_suffixes) or stem.endswith(self._scan_suffixes)
                if op == "C":
                    if indexed:
                        prev = self._lru.get(stem)
                        if prev is None:
                            self._lru[stem] = size
                            self._total_bytes += size
                            self._foreign_indexed.add(stem)
                            self._foreign_indexed_bytes += size
                            c["indexed_bytes"] = c.get("indexed_bytes", 0) + size
                            c["indexed_entries"] = c.get("indexed_entries", 0) + 1
                            c["seen_bytes"] = c.get("seen_bytes", 0) + size
                            c["seen_entries"] = c.get("seen_entries", 0) + 1
                            added += 1
                        elif prev != size and stem not in self._pending_writes:
                            self._lru[stem] = size
                            self._total_bytes += size - prev
                            if stem in self._foreign_indexed:
                                self._foreign_indexed_bytes += size - prev
                            c["indexed_bytes"] = c.get("indexed_bytes", 0) + size - prev
                            c["seen_bytes"] = c.get("seen_bytes", 0) + size - prev
                    else:
                        if self._writes_shared_keys:
                            self._enforced_foreign_bytes += size
                        c["foreign_bytes"] = c.get("foreign_bytes", 0) + size
                        c["seen_bytes"] = c.get("seen_bytes", 0) + size
                        c["seen_entries"] = c.get("seen_entries", 0) + 1
                        added += 1
                else:  # "E"
                    if indexed:
                        prev = self._lru.get(stem)
                        if prev is not None and stem not in self._pending_writes:
                            del self._lru[stem]
                            self._total_bytes -= prev
                            self.kept.pop(stem, None)
                            if stem in self._foreign_indexed:
                                self._foreign_indexed.discard(stem)
                                self._foreign_indexed_bytes -= prev
                            c["indexed_bytes"] = max(0, c.get("indexed_bytes", 0) - prev)
                            c["indexed_entries"] = max(0, c.get("indexed_entries", 0) - 1)
                            c["seen_bytes"] = max(0, c.get("seen_bytes", 0) - prev)
                            c["seen_entries"] = max(0, c.get("seen_entries", 0) - 1)
                            removed += 1
                    else:
                        if self._writes_shared_keys:
                            self._enforced_foreign_bytes = max(0, self._enforced_foreign_bytes - size)
                        c["foreign_bytes"] = max(0, c.get("foreign_bytes", 0) - size)
                        c["seen_bytes"] = max(0, c.get("seen_bytes", 0) - size)
                        c["seen_entries"] = max(0, c.get("seen_entries", 0) - 1)
                        removed += 1
            # the index is the truth for what it covers -- this owner's own
            # writes since the last census included, which no journal line of
            # another writer carries; the unindexed remainder is what the lines
            # moved it to
            unindexed_entries = max(0, c.get("seen_entries", 0) - c.get("indexed_entries", 0))
            c["indexed_bytes"] = self._total_bytes
            c["indexed_entries"] = len(self._lru)
            c["seen_bytes"] = self._total_bytes + c.get("foreign_bytes", 0)
            c["seen_entries"] = len(self._lru) + unindexed_entries
            seen = c["seen_bytes"]
            c["fraction"] = (c["indexed_bytes"] / seen) if seen > 0 else 1.0
            c["foreign_indexed_bytes"] = self._foreign_indexed_bytes
            c["mode"] = "journal"
            c["journal_records"] = len(records)
            c["walk_s"] = round(time.monotonic() - t0, 3)
            self._scan_census = c
            census = self.index_coverage()
        if self._writes_shared_keys:
            self._check_index_coverage()
        logger.info(
            f"HiCacheFile eviction index updated from the journal at wake: "
            f"{len(records)} line(s) ({nbytes} B) from "
            f"{len(self._journal_reader.state)} journal(s), +{added}/-{removed} files, "
            f"{census['indexed_entries']} of {census['seen_entries']} files indexed, "
            f"{(time.monotonic() - t0) * 1000:.0f} ms (no directory walk)"
            + (f"; read-recency: {touched} page(s) the other writers read moved to MRU "
               f"(L3-READ-RECENCY-1014)" if touched else "")
        )
        return census

    # -- persistent index (store_journal.py) --------------------------------

    def _attach_census(self) -> List[Tuple[float, str, int]]:
        """The attach census: from snapshot + journals when they hold, else ONE
        walk for the whole store. NF metal rc12z30c: launcher, PP0-2 and D TP0
        each walked (5 walks, one directory). Now the launcher writes the
        snapshot (l3_persist_attach); a rank that still finds none takes the
        store's lock, looks again, and only the first one walks -- writing the
        full map of the directory it walked -- while the others load it."""
        if getattr(self, "_journal", None) is None:
            return self._census_existing_files()
        t0 = time.monotonic()
        items, why = self._journal_load()
        if items is None:
            with _sj.snapshot_lock(self.file_path):
                items, why2 = self._journal_load()
                if items is None:
                    return self._attach_walk(why2 or why)
            why = f"{why2} (behind the one walk: {why})"
        return self._attach_from_items(items, why, t0)

    def _attach_walk(self, why: str) -> List[Tuple[float, str, int]]:
        """The one walk (caller holds the store lock): the census, and the
        full map of the directory persisted as the snapshot at once."""
        logger.info(f"HiCacheFile index: FULL WALK at attach -- {why}")
        self._journal_collect = []
        try:
            entries = self._census_existing_files()
            collected = self._journal_collect
        finally:
            self._journal_collect = None
        self._journal_source = f"walk ({why})"
        collected.sort(key=lambda it: it[0])
        self._journal_write_snapshot(collected, len(collected))
        return entries

    def _attach_from_items(self, items, why: str, t0: float) -> List[Tuple[float, str, int]]:
        class _St:
            __slots__ = ("st_mtime", "st_size", "st_blocks")

            def __init__(self, m, n):
                self.st_mtime, self.st_size, self.st_blocks = m, n, 0

        real = self._iter_existing
        self._iter_existing = lambda: ((stem, _St(m, n)) for stem, (m, n) in items.items())
        try:
            entries = self._census_existing_files()
        finally:
            self._iter_existing = real
        self._journal_source = why
        logger.info(f"HiCacheFile index LOADED at attach: {why}, {len(items)} files, "
                    f"{(time.monotonic() - t0) * 1000:.0f} ms (no directory walk)")
        return entries

    def _journal_load(self):
        """``(items, provenance)`` from snapshot + journals, or ``(None, why)``."""
        epoch = _sj.attach_epoch()

        def _stat(stem):
            try:
                st = os.stat(self._path_for_stem(stem))
            except OSError:
                return None
            return (st.st_mtime, self._allocated_size(st))

        return _sj.load_index(
            self.file_path, own_path=self._journal.path if self._journal is not None else None,
            skip_epoch_from=epoch if epoch > 0 else None, stat_size=_stat)

    def _journal_after_attach(self) -> None:
        """Every owner sets where its journal reads start (this boot's journals
        from offset 0; the snapshot writer already persisted and compacted)."""
        self._journal_items = None
        if self._journal_reader is None:
            return
        epoch = _sj.attach_epoch()
        self._journal_reader.mark(epoch_below=epoch if epoch > 0 else None)

    def _journal_write_snapshot(self, items, n: int) -> None:
        """Whoever walked persists the full map at once (the caller holds the
        store lock) -- streamed from ``items`` (R4) -- and folds the earlier
        boots' journals in. Any group: the first process that needs the
        index is the one that walks (P starts before D)."""
        epoch = _sj.attach_epoch()
        try:
            n, nbytes, gone = _sj.persist(self.file_path, items, n, epoch)
            logger.info(f"HiCacheFile index SNAPSHOT written: {n} files, {nbytes} B "
                        f"({self._journal_source}); {gone} journal(s) of earlier boots compacted; "
                        f"host RAM of this index ~{n * _sj.RAM_BYTES_PER_ENTRY / (1 << 20):.0f} MiB "
                        f"({_sj.RAM_BYTES_PER_ENTRY} B/entry) per owner")
        except (OSError, ValueError) as e:
            logger.warning(f"HiCacheFile index snapshot NOT written ({e}); the next attach walks")

    def forget(self, stems) -> int:
        """ENOENT at a read: these indexed pages have no file. Struck, and an
        ``E`` line so the sibling's index strikes them too. Returns the count."""
        n = 0
        now = time.time()
        with self._lock:
            for stem in stems:
                prev = self._lru.get(stem)
                if prev is None or stem in self._pending_writes:
                    continue
                del self._lru[stem]
                self._total_bytes -= prev
                if self._anchor_book is not None and ".mamba" in stem and not self._is_old(stem):
                    self._anchor_book.forget(_ap_key(stem))
                if stem in self._foreign_indexed:
                    self._foreign_indexed.discard(stem)
                    self._foreign_indexed_bytes -= prev
                n += 1
                if self._journal is not None:
                    self._journal.write("E", now, prev, stem)
                self.kept.pop(stem, None)
        return n

    def journal_sync_async(self) -> None:
        """fsync this rank's journal on a thread -- called after the sleep leg
        committed, never inside it (a flip is never slowed)."""
        jn = getattr(self, "_journal", None)
        if jn is None:
            return
        threading.Thread(target=jn.sync, name="pdflip-l3-journal-fsync", daemon=True).start()

    def _path_for_stem(self, stem: str) -> str:
        """The file this stem names. One join, so the evictor, the
        accounting and the pin ledger all stat the same path."""
        return os.path.join(self.file_path, f"{stem}.bin")


    def _anchor_book_attach(self) -> None:
        """L3ANCHOR-1102: arm the anchor policy (store owner only: this runs after the owner-only return of
        ``__init__``) -- load the book's journal for the state files this index holds, bind their stems."""
        from flliper.srt.mem_cache import l3_anchor_policy as _ap

        if not _ap.policy_on():
            return
        try:
            stems, mt = {}, {}
            for stem in self._lru:
                if ".mamba" in stem and not self._is_old(stem):   # (the book knows a state by its hash alone: an old file must not stand for the new one beside it)
                    k = _ap.key_of_stem(stem)
                    stems[k] = stem
                    try:
                        mt[k] = os.stat(self._path_for_stem(stem)).st_mtime
                    except OSError:
                        pass
            got = _ap.BOOK.attach_store(self.file_path, stems, mt)
            self._anchor_book = _ap.BOOK
            try:   # RULE HOLD: what the ceiling is measured against (the LRU's file sizes, the store's cap)
                _ap.BOOK.configure_rule(self._lru.get, lambda: int(self.max_size_bytes))
            except Exception:  # noqa: BLE001
                pass
            _ap.register_evictor(self)   # ankerlimit-1110: the tree's cap drain reaches this evictor through the policy module
            logger.info("L3ANCHOR attach: %d state files indexed, journal records=%d kept=%d anchors=%d adopted=%d (state files the journal did not know: taken into the book) "
                        "(spacing=%d tokens; surplus anchors are evicted first, leaves last by LRU, the deepest anchor "
                        "of a running/queued request never, no write is ever refused for an anchor -- "
                        "FLLIPER_FORMHP_L3_ANCHOR_POLICY)",
                        len(stems), got["journal_records"], got["kept"], got["anchors"], got.get("adopted", 0), _ap.spacing_tokens())
            # P0E: NO dead-anchor judgement here -- the L2 tier (arenas) is not asked yet and every anchor carries its file's old mtime; the judgement and
            # the health line follow in ``dead_judge_now`` once the owner has installed the L2 probe
        except Exception as exc:  # noqa: BLE001 - the policy is an accelerator of the cap, never a gate on attach
            self._anchor_book = None
            logger.warning("L3ANCHOR attach failed (%r): plain LRU", exc)

    def _anchor_present_locked(self, stem: str) -> bool:
        """May this stem be taken out of turn as a surplus victim? Indexed, not an in-flight write, not the sibling
        group's, not pinned. Caller holds _lock."""
        return (stem in self._lru and stem not in self._pending_writes and stem not in self._foreign_indexed
                and not (self._pinned(stem)))

    #: P0D Fix 2: the per-path excess plan and the anchor census are re-derived at most this often (s)
    _ANCHOR_PLAN_TTL_S = 2.0

    def _anchor_census_note_locked(self, now: float, force: bool = False) -> None:
        """P0D Fix 2 live line + FEATURE-EFFECT ``p0d-anchor`` (instrument): the anchors by class and their share of the cap. ``ON`` line with the
        inputs at most once per 60 s (and at once when the grace / cap / share setting changed); metric = anchor bytes / cap against the invariant
        ``MAX_SHARE`` (230az: 142.5 of 150 GB = 0.95). Called with or without ``_lock`` (``_lru.get`` is one atomic dict read; the book has its own lock)."""
        try:
            from flliper.srt.mem_cache import l3_anchor_policy as _ap
            from flliper.srt import feature_effect as fe

            book = self._anchor_book
            if book is None:
                return
            grace = _ap.leaf_grace_s()
            key = (grace, _ap.max_per_path(), _ap.max_share())
            line_due = force or now - self._anchor_census_at > 60.0 or _P0D_SAID.get("anchor") != key
            # review M1: the census is O(B) (O(B x depth) with the chain walk) under the book lock -- cached for ``_ANCHOR_PLAN_TTL_S``, the
            # chain walk (``max_path``) only for the minute line; an anchor commit between two refreshes costs one clock read
            cached = self._anchor_census_cache
            if cached is not None and not force and now - cached[0] < self._ANCHOR_PLAN_TTL_S and not (line_due and not cached[1]["depth"]):
                return
            c = book.census(self._lru.get, depth=line_due)
            self._anchor_census_cache = (now, c)
            cap = max(1, int(self.max_size_bytes))
            held = c["prot_b"] + c["evict_leaf_b"] + c["inner_b"] + c["hard_b"]
            share = held / cap
            limit = _ap.max_share() or 1.0
            if "p0d-anchor" not in fe._FEATURES:
                def _v(f, win_s):
                    g = n = f.counters   # gauges live in the counters (the window's snapshot copies only samples / counters)
                    m = f.samples.get("metric", [])
                    last = m[-1] if m else 0.0
                    extra = ("anchor_gb=%.1f protected_gb=%.1f evictable_leaf_gb=%.1f inner_gb=%.1f hard_gb=%.1f anchors=%d protected=%d "
                             "evictable_leaves=%d inner=%d max_path=%d path_cap_evicted=%d share_evicted=%d leaf_evicted=%d limit=%.2f" % (
                                 g.get("g_anchor", 0.0), g.get("g_prot", 0.0), g.get("g_evict", 0.0), g.get("g_inner", 0.0), g.get("g_hard", 0.0),
                                 int(n.get("n_anchors", 0)), int(n.get("n_prot", 0)), int(n.get("n_evict", 0)), int(n.get("n_inner", 0)),
                                 int(n.get("n_max_path", 0)), int(n.get("n_path_evicted", 0)), int(n.get("n_share_evicted", 0)),
                                 int(n.get("n_leaf_evicted", 0)), g.get("g_limit", 0.0)))
                    lim = g.get("g_limit", 1.0)
                    if last > lim + 0.02 and n.get("n_evictable_now", 0) > 0:
                        return "IMPL_GAP", "anchors hold %.2f of the L3 cap (invariant %.2f) with evictable anchors left" % (last, lim), extra
                    return "OK", "anchors hold %.2f of the L3 cap (invariant %.2f)" % (last, lim), extra

                fe.register("p0d-anchor", "anchor_share_of_cap", limit, None, cost="one_O(B)_census_per_2s", lower_is_better=True,
                            physics_src="unknown(no_measured_floor)", verdict_fn=_v)
            f = fe._FEATURES["p0d-anchor"]
            f.counters.update({"g_anchor": held / 2 ** 30, "g_prot": c["prot_b"] / 2 ** 30, "g_evict": c["evict_leaf_b"] / 2 ** 30,
                               "g_inner": c["inner_b"] / 2 ** 30, "g_hard": c["hard_b"] / 2 ** 30, "g_limit": limit,
                               "n_anchors": c["anchors"], "n_prot": c["prot_n"], "n_evict": c["evict_leaf_n"], "n_inner": c["inner_n"],
                               "n_max_path": c["max_path"], "n_path_evicted": self._anchor_excess_evicted,
                               "n_share_evicted": self._anchor_share_evicted, "n_leaf_evicted": self._anchor_leaf_evicted,
                               "n_evictable_now": c["evict_leaf_n"] + c["inner_n"]})
            fe.observe("p0d-anchor", share)
            if line_due:
                self._anchor_census_at = now
                _P0D_SAID["anchor"] = key
                logger.info("P0D-ANCHOR ON fn=anchor_policy (leaf grace %.0f s, <= %d anchors per path, anchors <= %.2f of the cap, forks stay, a "
                            "running/queued request's anchor never) inputs: anchors=%d anchor_gb=%.1f of cap_gb=%.1f share=%.2f "
                            "protected(running or touched within the grace)=%d/%.1f GB evictable_leaves(older)=%d/%.1f GB inner=%d/%.1f GB "
                            "hard(running)=%d/%.1f GB forks=%d max_path=%d path_cap_evicted=%d share_evicted=%d leaf_evicted=%d unknown_size=%d",
                            grace, _ap.max_per_path(), _ap.max_share(), c["anchors"], held / 2 ** 30, cap / 2 ** 30, share, c["prot_n"],
                            c["prot_b"] / 2 ** 30, c["evict_leaf_n"], c["evict_leaf_b"] / 2 ** 30, c["inner_n"], c["inner_b"] / 2 ** 30,
                            c["hard_n"], c["hard_b"] / 2 ** 30, c["fork_n"], c["max_path"], self._anchor_excess_evicted,
                            self._anchor_share_evicted, self._anchor_leaf_evicted, c["unknown_size"])
                try:   # RULE HOLD instrument (hf7d6): what the tree's rule protects, what the ceiling cut, what was passed over / released / found dead under a hold
                    rs = book.rule_summary()
                    if rs["n_held"] or rs["sets"]:
                        logger.info("L3ANCHOR RULE-HOLD ON fn=rule_hold (the anchors the TREE keeps as a rule role are protected in L3: until the tree takes them or the session is untouched for %.0f s; ceiling %.2f x cap) "
                                    "S_prot_gb=%.1f of max_gb=%.1f n_sess=%d held_keys=%d protected=%d by_role=%s ceiling_takes=%d unprotected_sessions=%d skips=%d page_skips=%d released_steps=%d/%d keys "
                                    "capped_clear=%d expired_sessions=%d restored=%d dead_under_rule=%d sets=%d unheld=%d", _ap.rule_ttl_s(), _ap.rule_max_share(), rs["prot_bytes"] / 2 ** 30,
                                    _ap.rule_max_share() * cap / 2 ** 30, rs["n_sess"], rs["n_held"], rs["n_prot"], rs["by_role"], rs["ceiling_takes"], rs["unprotected_sessions"], rs["skips"],
                                    rs["page_skips"], rs["released_steps"], rs["released_keys"], rs["capped_clear"], rs["expired_sessions"], rs["restored"], rs["dead_under_rule"], rs["sets"], rs["unheld"])
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                if grace < 0:
                    logger.info("P0D-ANCHOR BLOCKED fn=anchor_policy reason=grace<0 (FLLIPER_FORMHP_L3_ANCHOR_LEAF_GRACE_S: the old unbounded "
                                "leaf protection; the invariant cannot hold)")
                if _ap.max_share() <= 0.0:
                    logger.info("P0D-ANCHOR BLOCKED fn=anchor_policy reason=share_off (FLLIPER_FORMHP_L3_ANCHOR_MAX_SHARE <= 0 or >= 1)")
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    _KV_STEM_RE = re.compile(r"^[0-9a-f]{64}_")

    def _present_locked(self, stems) -> List[bool]:
        """P0E: is each stem present -- in this index, a pending write, the shared L3 stem index (the sibling group's) or COMPLETE in an L2 arena
        (``_anchor_alive_l2``)? Any doubt (unreadable index / arena) = present. Caller holds ``_lock``."""
        lru, pend = self._lru, self._pending_writes
        out = [(x in lru or x in pend) for x in stems]
        miss = [i for i, ok in enumerate(out) if not ok]
        if not miss:
            return out
        idx = getattr(self, "l3_index", None)
        if idx is not None:
            try:
                for i, ok in zip(list(miss), idx.has([stems[i] for i in miss])):
                    if ok:
                        out[i] = True
                miss = [i for i in miss if not out[i]]
            except Exception:  # noqa: BLE001 -- unreadable index: present
                return [True] * len(out)
            if not miss:
                return out
        hook = self._anchor_alive_l2
        if hook is None:
            return out
        try:
            for i, ok in zip(miss, hook([stems[i] for i in miss])):
                if ok:
                    out[i] = True
        except Exception:  # noqa: BLE001 -- the L2 tier unreadable: present
            return [True] * len(out)
        return out

    def _anchor_stems(self, stem: str, probe) -> List[str]:
        key = _ap_key(stem)
        sfx = stem.partition(".mamba")[2]
        stems = [key + sfx]
        if self._qsa_in_store_locked():
            stems.append(f"{key}.qsa_indexer{sfx}")   # the end page's index page (a KV page waits for it: the pair rule)
        if probe:
            stems.extend(h + sfx for h in probe)
        return stems

    def _anchor_alive_locked(self, stem: str, probe) -> bool:
        """P0E: can the anchor ``stem`` continue a conversation -- is its KV prefix present? The KV stems probed: the anchor's own END page (its key is
        the node's last page hash, the KV page of the same hash), its index page when the store carries them, and the sampled path pages ``probe`` (the same
        ``{hash}{suffix}`` stems ``front_store.StorePresence`` asks), through ``_present_locked``. Any doubt = alive."""
        return all(self._present_locked(self._anchor_stems(stem, probe)))

    def _anchor_orphans_locked(self, stem: str, probe) -> List[str]:
        """P0E I3 (review): the KV + index pages of a dead anchor's path that stand BEHIND its first missing page. A page hash is a chain hash -- every
        conversation that uses it passes through the missing page -- so these pages can never be matched by anyone: only the sampled pages and the end page
        are known, those present in this index are returned. Pages BEFORE the first missing one (the shared prefix) are never listed."""
        key = _ap_key(stem)
        sfx = stem.partition(".mamba")[2]
        pages = list(probe or ()) + [key]                      # root .. leaf
        pres = self._present_locked([h + sfx for h in pages])
        try:
            m = pres.index(False)
        except ValueError:
            return []
        out = []
        for h in pages[m + 1:]:
            out.append(h + sfx)
            out.append(f"{h}.qsa_indexer{sfx}")
        return [x for x in out if x in self._lru]

    def _qsa_in_store_locked(self) -> bool:
        """Does this store carry ``.qsa_indexer`` index pages at all (the newest 64 entries)? A model without them must not need them."""
        if self._qsa_seen:
            return True
        n = 0
        for st in reversed(self._lru):
            n += 1
            if ".qsa_indexer" in st:
                self._qsa_seen = True
                return True
            if n >= 64:
                break
        return False

    def _dead_kv_suffix_ok_locked(self, sfx: str) -> bool:
        """The probe builds KV stems as ``{hash}{anchor suffix}``: checked against the KV stems this index really holds (newest 64) -- a different
        suffix would make every anchor look dead."""
        n = seen = 0
        for st in reversed(self._lru):
            seen += 1
            if seen > 256:          # review F3: bounded under the lock (a store of few KV pages must not be walked whole: 140k entries = 10-20 ms)
                break
            if self._KV_STEM_RE.match(st):
                if not st.endswith(sfx) or st[64:] != sfx:
                    return False
                n += 1
                if n >= 8:
                    break
        return True

    def _dead_scan_locked(self, now_m: float) -> None:
        """P0E: judge the next ``_dead_scan_n`` anchors of the book (a cursor), mark the dead ones. Index lookups and C calls only, no I/O; the batch size
        adapts to ``DEAD_SCAN_S``. Caller holds ``_lock``."""
        from flliper.srt.mem_cache import l3_anchor_policy as _ap

        book = self._anchor_book
        if book is None or not _ap.dead_first_on():
            self._dead_note(now_m, "BLOCKED", "reason=off (FLLIPER_FORMHP_L3_ANCHOR_DEAD_FIRST=0)")
            return
        t0 = time.perf_counter()
        batch = book.dead_scan_batch(self._dead_scan_n, _ap.dead_min_age_s())
        # review (anchorshare): the suffix check runs per anchor (per distinct suffix, once per scan) -- the adoption brings old files of other forms into the book, one
        # foreign anchor must not decide the whole batch; an anchor whose suffix does not match the KV stems of the index is left unjudged
        ok_sfx: Dict[str, bool] = {}
        blocked = 0
        st = self._dead_stats
        self._dead_blocked = None
        for key, stem, probe in batch:
            sfx = stem.partition(".mamba")[2]
            if sfx not in ok_sfx:
                ok_sfx[sfx] = self._dead_kv_suffix_ok_locked(sfx)
            if not ok_sfx[sfx]:
                blocked += 1
                continue
            alive = self._anchor_alive_locked(stem, probe)
            book.mark_dead(key, not alive)
            st["scanned"] += 1
            st["alive" if alive else "dead"] += 1
        if blocked:
            self._dead_blocked = "kv_suffix_mismatch"
            self._dead_note(now_m, "BLOCKED", "reason=kv_suffix_mismatch (%d anchor(s) of this batch have a suffix the KV stems of this index do not end in: left unjudged)" % blocked)
        ms = (time.perf_counter() - t0) * 1000.0
        st["ms"] = ms
        st["scans"] += 1
        self._dead_scan_n = max(16, self._dead_scan_n // 2) if ms > _ap.DEAD_SCAN_S * 1000.0 else min(_ap.DEAD_SCAN_N, self._dead_scan_n * 2)
        self._dead_note(now_m, "ON", "")

    def dead_judge_now(self, tag: str = "seed") -> None:
        """P0E (review F1): the first judgement of the seeded store + the ``L3-HEALTH`` line, called by the owner AFTER it installed the L2 probe
        (``_anchor_alive_l2``). Without a probe nothing is judged (an anchor whose KV pages sit in a surviving /dev/shm arena must not be called dead)."""
        try:
            if self._anchor_book is None or self._anchor_alive_l2 is None:
                return
            with self._lock:
                now = time.monotonic()
                self._dead_scan_all_locked(now)
                self._l3_health_locked(now, tag)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _dead_scan_all_locked(self, now_m: float, budget_s: float = 0.05) -> None:
        """P0E: one full pass of the dead-anchor judgement (the attach: the health line must name the dead anchors of the store it just seeded)."""
        from flliper.srt.mem_cache import l3_anchor_policy as _ap

        t0 = time.perf_counter()
        for _ in range(512):
            before = self._dead_stats["scanned"]
            self._dead_scan_locked(now_m)
            lst = getattr(self._anchor_book, "_scan_list", None) or []
            if self._dead_blocked or time.perf_counter() - t0 > budget_s or getattr(self._anchor_book, "_scan_pos", 0) >= len(lst) \
                    or self._dead_stats["scanned"] == before:
                break

    def _l3_health_locked(self, now_m: float, tag: str = "periodic") -> None:
        """P0E acceptance line I5: ``L3-HEALTH`` after the seed (and every 10 min): what the store holds -- files, KV pages, index pages, anchors, dead
        anchors, the anchors' share of the cap. O(entries) under the lock (~15 ms per 140k entries), once per 10 min. The per-request ``cached/prompt``
        of a returning conversation is the ``#cached-token`` / ``#new-token`` of the existing ``Prefill batch`` line (aim: >= 90 % for a conversation whose
        KV was in L3 before the boot)."""
        try:
            if tag == "periodic" and now_m - self._health_at < 600.0:
                return
            self._health_at = now_m
            kv = qsa = mam = other = unbooked = 0
            kv_b = mam_b = 0
            _bk = self._anchor_book
            for st, sz in self._lru.items():
                if ".mamba" in st:
                    mam += 1
                    mam_b += sz
                    if _bk is not None and _ap_key(st) not in _bk:
                        unbooked += 1
                elif ".qsa_indexer" in st:
                    qsa += 1
                elif self._KV_STEM_RE.match(st):
                    kv += 1
                    kv_b += sz
                else:
                    other += 1
            c = self._anchor_book.census(self._lru.get, depth=False) if self._anchor_book is not None else {}
            cap = max(1, int(self.max_size_bytes))
            orphan_est = 0   # KV pages sampled under dead anchors only (a lower bound of the KV that no live anchor can reach)
            if self._anchor_book is not None:
                try:
                    recs, lru = self._anchor_book._recs, self._lru
                    sfx = next((st.partition(".mamba")[2] for st in lru if ".mamba" in st), "")
                    for h, ks in list(self._anchor_book._by_page.items()):
                        if ks and all((recs.get(k) is not None and recs[k].dead) for k in ks) and (h + sfx) in lru:
                            orphan_est += 1
                except Exception:  # noqa: BLE001
                    pass
            logger.info("L3-HEALTH %s files=%d kv_pages=%d qsa_pages=%d anchors=%d (book=%d) dead_anchors=%d dead_gb=%.1f anchor_share=%.2f anchor_gb=%.1f "
                        "kv_gb=%.1f cap_gb=%.1f other=%d dead_evicted=%d cascaded=%d orphan_kv_est=%d orphans_evicted=%d unbooked=%d adopted=%d adopted_commit=%d fork_marked=%d fork_gb=%.2f fork_kept=%d", tag, len(self._lru), kv, qsa, mam,
                        len(self._anchor_book) if self._anchor_book is not None else 0, c.get("dead_n", 0), c.get("dead_b", 0) / 2 ** 30,
                        mam_b / cap, mam_b / 2 ** 30, kv_b / 2 ** 30, cap / 2 ** 30, other, self._anchor_dead_evicted,
                        getattr(self._anchor_book, "cascaded", 0), orphan_est, self._anchor_orphans_evicted, unbooked,
                        getattr(self._anchor_book, "adopted_n", 0), getattr(self._anchor_book, "adopted_commit_n", 0),
                        c.get("fork_marked_n", 0), c.get("fork_marked_b", 0) / 2 ** 30, getattr(self._anchor_book, "fork_kept", 0))   # branchanchor v2: what the tree's marks cost
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _dead_note(self, now: float, kind: str, why: str) -> None:
        """P0E live line + FEATURE-EFFECT ``p0d-dead`` (instrument): per minute ``P0D-DEAD ON|BLOCKED`` with the inputs; metric = plain-LRU victims
        taken while a dead anchor existed (Soll 0: the dead go first)."""
        try:
            from flliper.srt import feature_effect as fe

            self._l3_health_locked(now)
            if "p0d-dead" not in fe._FEATURES:
                def _v(f, win_s):
                    k = f.counters
                    extra = ("scanned=%d dead=%d alive=%d dead_evicted=%d lru_while_dead=%d dead_anchors=%d dead_gb=%.1f scan_ms_last=%.2f batch=%d" % (
                        int(k.get("scanned", 0)), int(k.get("dead", 0)), int(k.get("alive", 0)), int(k.get("dead_evicted", 0)),
                        int(k.get("lru_while_dead", 0)), int(k.get("g_dead_n", 0)), k.get("g_dead_gb", 0.0), k.get("g_ms", 0.0), int(k.get("g_batch", 0))))
                    if k.get("lru_while_dead", 0) > 0:
                        return "IMPL_GAP", "%d plain-LRU victim(s) taken while dead anchors existed" % k["lru_while_dead"], extra
                    return "OK", "dead anchors go first", extra

                fe.register("p0d-dead", "lru_victims_while_dead_anchors_exist", 0.0, 0.0, cost="index_lookups_per_scan_le_4ms", lower_is_better=True,
                            physics_src="0(a_dead_anchor_never_waits_behind_a_live_file)", verdict_fn=_v)
            f = fe._FEATURES["p0d-dead"]
            st = self._dead_stats
            c = (self._anchor_census_cache or (0, {}))[1]
            f.counters.update({"scanned": st["scanned"], "dead": st["dead"], "alive": st["alive"],
                               "g_dead_n": c.get("dead_n", 0), "g_dead_gb": c.get("dead_b", 0) / 2 ** 30, "g_ms": st["ms"], "g_batch": self._dead_scan_n})
            fe.observe("p0d-dead", 0.0)
            if now - self._dead_line_at > 60.0 or self._dead_line_kind != kind:
                self._dead_line_at, self._dead_line_kind = now, kind
                logger.info("P0D-DEAD %s fn=dead_first (an anchor whose KV prefix is not in L3/L2 can never continue: taken before every other policy, grace or "
                            "not; judged after %.0f s of age; the end page + %d sampled path pages are probed) inputs: scanned=%d dead=%d alive=%d "
                            "dead_anchors=%d dead_gb=%.1f dead_evicted=%d scan_ms_last=%.2f batch=%d l2_probe=%s %s",
                            kind, _ap_dead_min_age(), _ap_probe_samples(), st["scanned"], st["dead"], st["alive"], c.get("dead_n", 0),
                            c.get("dead_b", 0) / 2 ** 30, self._anchor_dead_evicted, st["ms"], self._dead_scan_n,
                            "on" if self._anchor_alive_l2 is not None else "off(L3 index only)", why)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _excess_victim_locked(self, allow_grace: bool = True, _again: bool = False) -> Optional[str]:
        """P0D Fix 2: the next anchor the POLICY takes ahead of the LRU, or None: (1) an anchor beyond ``MAX_PER_PATH`` on its path (the shallowest
        inner single-child ones, never a leaf, a fork or a running request's anchor; oldest book time first), then (2) when the anchors' bytes are
        above ``MAX_SHARE x cap``: the oldest anchors past their grace (``AnchorBook.share_plan``) until the surplus bytes are covered. The plan is
        re-derived at most every ``_ANCHOR_PLAN_TTL_S``; one victim per call, the hard protection is checked again at the unlink. Caller holds
        ``_lock``. Returns the stem; ``self._policy_kind`` names the class of the victim ("path" / "share" / "share_grace" = a leaf inside its
        grace or a fork, the last resort, only with ``allow_grace``)."""
        from flliper.srt.mem_cache import l3_anchor_policy as _ap

        book = self._anchor_book
        if book is None:
            return None
        cap_pp, share = _ap.max_per_path(), _ap.max_share()
        dead_on = _ap.dead_first_on()
        if cap_pp <= 0 and share <= 0.0 and not dead_on:
            return None
        now = time.monotonic()
        plan = self._excess_plan
        if plan is None or (plan[2] >= len(plan[1]) and now - plan[0] > self._ANCHOR_PLAN_TTL_S) or now - plan[0] > 4 * self._ANCHOR_PLAN_TTL_S:
            victims = []
            if dead_on:
                self._dead_scan_locked(now)           # P0E: the next batch of the book is judged ...
                victims = [(st, "dead") for st in book.dead_plan(self._anchor_present_locked, min_age_s=_ap.dead_min_age_s())]   # ... and the dead ones go before every other policy
            if cap_pp > 0:
                taken0 = {st for st, _k in victims}
                victims += [(st, "path") for st in book.excess_plan(self._anchor_present_locked, cap_pp) if st not in taken0]
            if share > 0.0:
                c = book.census(self._lru.get, depth=False)   # once per plan refresh (>= TTL apart), not per call
                held = c["prot_b"] + c["evict_leaf_b"] + c["inner_b"] + c["hard_b"]
                over = int(held - share * max(1, int(self.max_size_bytes)))
                if over > 0:
                    taken = {st for st, _k in victims}
                    victims += [(st, "share_rule" if ig == "rule" else ("share_grace" if ig else "share"))
                                for st, ig in book.share_plan(self._anchor_present_locked, self._lru.get, over) if st not in taken]
            plan = self._excess_plan = [now, victims, 0, 0]
            self._anchor_census_note_locked(now)
        while plan[2] < len(plan[1]):
            stem, kind = plan[1][plan[2]]
            if kind in ("share_grace", "share_rule") and not allow_grace:
                return None        # the stepwise driver never takes a leaf inside its grace / a fork: only a cap that needs room does
            plan[2] += 1
            k = _ap_key(stem)
            if k in book and self._anchor_present_locked(stem) and not book.hard_protected(k):
                if kind != "dead" and k in self._pot_used and book.is_leaf(k):
                    continue           # (FORMHP-L3D POT: the last state of a conversation that goes on. Without it nothing of what the disk has of it can be used)
                if kind == "dead":
                    # the plan is up to 2 s old and a prefix may have arrived since: judged again at the unlink, under the lock
                    rec = book._recs.get(k)
                    if rec is None or not rec.dead or (book._clock() - rec.t) < _ap.dead_min_age_s():
                        plan[3] += 1
                        continue
                    if self._anchor_alive_locked(stem, rec.probe):
                        rec.dead = False
                        plan[3] += 1
                        continue
                self._policy_kind = kind
                return stem
        if plan[3] and share > 0.0 and not _again:
            # FORMHP-L3-ROOM: some of the dead were not (their pages lie in host RAM), and the share had counted on their bytes. Without a new plan nothing of the
            # policy was left to take for 2 s, and pages of K/V went in the states' place: 0.5 GiB of them were left beside 12.6 of states, in a store of 14 whose half is the states'
            self._excess_plan = None
            return self._excess_victim_locked(allow_grace, _again=True)
        return None

    def _policy_evict_one_locked(self, skip: Optional[str] = None, allow_grace: bool = True) -> Tuple[Optional[str], int]:
        """P0D Fix 2: take ONE policy victim (``_excess_victim_locked``) through the one eviction step (index, l3_index, on_evict, journal, book),
        account it by kind and tell the policy hook (no rewrite of a policy victim). ``(None, 0)`` = nothing due or not takeable (the caller goes on
        with the LRU); ``skip`` = a stem never taken (the anchor just written). Caller holds ``_lock``."""
        _ov = self._excess_victim_locked(allow_grace)
        if _ov is None or _ov == skip:
            return None, 0
        _kind = getattr(self, "_policy_kind", "path")
        _orph = []
        if _kind == "dead":
            _rec = self._anchor_book._recs.get(_ap_key(_ov))
            _orph = self._anchor_orphans_locked(_ov, getattr(_rec, "probe", None))
        self._evict_kind_now = _kind   # INSTRUMENT: the class of this take for ``_l3sec_on_evict`` (hf7d3 -> hf7d5 EVICT-HELD counters); every other take reads "lru"
        try:
            outcome, freed = self._evict_one_lru_locked(only_stem=_ov)
        finally:
            self._evict_kind_now = None
        if outcome != "evicted":
            return None, 0
        for _o in _orph:   # P0E I3: the pages behind the break are unreachable for everyone -- they go with the dead anchor
            if _o in self._lru:
                self._evict_kind_now = "orphan"
                try:
                    _oo, _of = self._evict_one_lru_locked(only_stem=_o)
                finally:
                    self._evict_kind_now = None
                if _oo == "evicted":
                    self._anchor_orphans_evicted += 1
                    freed += _of
                    _p0d_count("orphans_evicted")
        _hook = getattr(self, "_on_policy_evict", None)
        if _hook is not None:
            try:
                _hook(_ov)
            except Exception:  # noqa: BLE001 -- the hook is an accelerator of the policy
                pass
        if _kind == "dead":
            self._anchor_dead_evicted += 1
            try:
                from flliper.srt import feature_effect as _fe

                _fe.count("p0d-dead", "dead_evicted")
            except Exception:  # noqa: BLE001
                pass
        elif _kind.startswith("share"):
            self._anchor_share_evicted += 1
        else:
            self._anchor_excess_evicted += 1
        _p0d_count("dead_evicted" if _kind == "dead" else ("share_evicted" if _kind.startswith("share") else "excess_evicted"))
        if _kind == "share_grace":
            _p0d_count("share_in_grace")
        _n = self._anchor_excess_evicted + self._anchor_share_evicted + self._anchor_dead_evicted
        if _n <= 16 or _n % 64 == 0:
            logger.info("L3ANCHOR POLICY-EVICT n=%d kind=%s stem=%s bytes=%d (dead: the anchor's KV prefix is not in L3/L2, it can never continue -- before every other policy; path-cap: an inner anchor beyond %d per path, its chain goes on; "
                        "share: the anchors held more than %.2f of the cap and this was the oldest past its grace; share_grace: none past its grace "
                        "was left, the invariant outranks the grace; a running/queued request's anchor is never taken, a leaf in its grace only as "
                        "that last resort)", _n, _kind, _ov, int(freed), _ap_cap_now(), _ap_share_now())
        return "evicted", freed

    def drop_capped(self, unmark_absent: bool = True) -> Tuple[int, int]:
        """ankerlimit-1110: the anchors the TREE's
        per-path cap took (group D, ``UnifiedRadixCache._pdflip_cap_path_states`` -> ``AnchorBook.mark_capped``) lose their FILE now, not at some later
        eviction pass. What holds a file back: a running / queued request's anchor and a prefetch claim (``hard_protected``), a sibling's page, a pin, an
        in-flight write -- all of them stay ``waiting`` and the tree's drain asks again (every ack, every cap run). ``(dropped, waiting)``. Takes the
        evictor's lock; one eviction step per file (index, journal, book), like a policy victim. The keys this store does not hold at all are left in
        ``self._capped_absent``; with ``unmark_absent`` (a single store) they are unmarked here, otherwise the caller (``drop_capped_now``: the book is
        shared by every store of the process) unmarks only what NO store holds."""
        book = self._anchor_book
        if book is None:
            return 0, 0
        todo = book.capped_keys()
        if not todo:
            return 0, 0
        dropped = waiting = 0
        # L3 backlog instrument (review 11.11.): WHY a capped anchor's file waits -- pending write, sibling group's
        # (foreign) file, a pin/claim, or the eviction step refused. The boot 093954 backlog (waiting 649, dropped 192)
        # had no reason breakdown; this names it so the fix can be built on a proven cause.
        w_pending_write = w_foreign = w_pin = w_evict_refused = 0
        absent = set()
        lock_ms = 0.0
        with self._lock:
            t_lock = time.monotonic()   # the hold time of the evictor lock, not the wait for it
            for key, stem in todo:
                if stem is None:
                    waiting += 1          # the book has not seen the file yet (a write in flight): asked again
                    w_pending_write += 1
                    continue
                if stem not in self._lru:
                    absent.add(key)       # not in THIS store's index (gone already, or another store's file)
                    if unmark_absent:
                        book.unmark_capped(key)
                    continue
                if book.hard_protected(key):
                    waiting += 1
                    w_pin += 1            # a running/queued request's deepest anchor (pin_live)
                    continue
                if not self._anchor_present_locked(stem):
                    waiting += 1
                    if stem in self._pending_writes:
                        w_pending_write += 1
                    elif stem in self._foreign_indexed:
                        w_foreign += 1    # the sibling group's file
                    elif self._pinned(stem):
                        w_pin += 1
                    else:
                        w_pending_write += 1
                    continue
                self._evict_kind_now = "capped"   # INSTRUMENT: the tree's own cap took this anchor (drop_capped) -- not "lru"
                try:
                    outcome, _freed = self._evict_one_lru_locked(only_stem=stem)
                finally:
                    self._evict_kind_now = None
                if outcome != "evicted":
                    waiting += 1
                    w_evict_refused += 1
                    continue
                dropped += 1
                book.unmark_capped(key)
                self._anchor_excess_evicted += 1
                _hook = getattr(self, "_on_policy_evict", None)
                if _hook is not None:
                    try:
                        _hook(stem)
                    except Exception:  # noqa: BLE001 -- the hook is an accelerator of the policy
                        pass
                _p0d_count("excess_evicted")
            lock_ms = (time.monotonic() - t_lock) * 1e3
        self._capped_absent = absent
        self._capped_wait_reasons = {"pending_write": w_pending_write, "foreign": w_foreign,
                                     "pin": w_pin, "evict_refused": w_evict_refused}
        if dropped or waiting:
            n = getattr(self, "_capped_dropped_n", 0) + dropped
            self._capped_dropped_n = n
            wn = getattr(self, "_capped_wait_n", 0) + 1
            self._capped_wait_n = wn
            if dropped and (n <= 16 or n % 64 < dropped):
                logger.info("L3ANCHOR CAPPED-DROP n=%d (+%d) waiting=%d waiting_pending_write=%d waiting_foreign=%d "
                            "waiting_pin=%d waiting_evict_refused=%d lock_ms=%.1f (the tree's per-path cap took these anchors: "
                            "their L3 files are removed now; a running/queued request's anchor and a prefetch claim wait for the next drain)",
                            n, dropped, waiting, w_pending_write, w_foreign, w_pin, w_evict_refused, lock_ms)
            elif wn <= 16 or wn % 64 == 0:
                logger.info("L3ANCHOR CAPPED-DROP WAITING waiting=%d waiting_pending_write=%d waiting_foreign=%d "
                            "waiting_pin=%d waiting_evict_refused=%d lock_ms=%.1f (no file dropped this drain; the reason "
                            "breakdown names why the capped anchors' L3 files wait)",
                            waiting, w_pending_write, w_foreign, w_pin, w_evict_refused, lock_ms)
        return dropped, waiting

    #: P0D Fix 2: the policy victims one anchor commit may take (stepwise: a boot with 142.5 GB of old anchors shrinks by what each new anchor
    #: adds, never in one blow)
    _SHARE_STEP_MAX = 2

    def _anchor_share_step_locked(self, new_stem: str) -> None:
        """P0D Fix 2 invariant, the stepwise driver: an anchor was just committed -- up to ``_SHARE_STEP_MAX`` policy victims (anchors beyond the
        per-path cap, then the oldest over the share of the cap) leave, so the anchors' bytes sink toward ``MAX_SHARE x cap`` by the amount each new
        anchor adds, with no pass over the whole store and no store-wide delete. The pass under cap pressure (``_evict_pass_locked``) takes the same
        victims first, unlimited, as room is needed. Caller holds ``_lock``."""
        self._anchor_census_note_locked(time.monotonic())   # the per-minute line, also when no eviction pass runs (throttled inside)
        for _ in range(self._SHARE_STEP_MAX):
            outcome, _freed = self._policy_evict_one_locked(skip=new_stem, allow_grace=False)
            if outcome != "evicted":
                break

    def _anchor_report(self) -> None:
        if self._anchor_book is not None:
            self._anchor_census_note_locked(time.monotonic())   # P0D Fix 2: the per-minute census line also when no policy victim was due
        cur = (self._anchor_skips, self._anchor_surplus)
        if self._anchor_book is None or cur == self._anchor_logged:
            return
        self._anchor_logged = cur
        logger.info("L3ANCHOR EVICT surplus_first=%d leaf_skips=%d book=%s bytes=%s (surplus = an intermediate "
                    "anchor whose removal leaves the gap to its neighbours <= spacing; a running request's deepest anchor "
                    "is never the victim; hard_bytes are not reclaimable)", cur[1], cur[0],
                    self._anchor_book.stats(), self._anchor_accounting_locked())

    def in_flight(self) -> List[str]:
        """The names whose write has not ended."""
        with self._lock:
            return list(self._pending_writes)

    def drop_named(self, stems, lock: bool = False) -> Tuple[List[str], List[str]]:
        """FORMHP-POOL-REBUILD: what these files hold may be wrong, so nobody reads them again, whatever keeps a file from an eviction
        (a rule's role, a pair, a pin). They leave the disk; with ``lock`` they stay on it under a name nobody reads
        (``l3_key_rule.LOCKED``). These files alone: neither a page's index file nor its K/V page goes with it, each is named itself or
        stays. A page the sibling group wrote stays: its lists are its own. -> (the names whose file is gone or locked, those to ask for
        again: their write has not ended, or the disk did not let go of one behind some it did). Raises where it lets go of none."""
        done: List[str] = []
        again: List[str] = []
        stems = list(stems)
        with self._lock:
            for k, stem in enumerate(stems):
                if stem in self._pending_writes:
                    again.append(stem)
                elif stem not in self._foreign_indexed:
                    try:
                        if self._drop_one_locked(stem, lock):
                            done.append(stem)
                    except OSError:
                        if not done:
                            raise
                        return done, again + stems[k:]
        return done, again

    def _drop_one_locked(self, stem: str, lock: bool) -> bool:
        """-> False: there was no such file any more. Caller holds ``_lock``."""
        if stem in self._lru:
            self._evict_kind_now = "rebuild-lock" if lock else "rebuild"
            try:
                outcome, freed = self._evict_one_lru_locked(only_stem=stem, force="lock" if lock else "drop")
            finally:
                self._evict_kind_now = None
            if outcome != "evicted":
                raise OSError(f"{stem} does not leave the disk")           # (said above, with the reason)
            return freed > 0
        try:                                                               # not in the index: a store without a cap keeps none; a file evicted since is gone already
            self._take_file(self._path_for_stem(stem), stem, lock)
        except FileNotFoundError:
            return False
        if getattr(self, "l3_index", None) is not None:
            self.l3_index.remove([stem])
        if self._on_evict is not None:
            self._on_evict(stem)
        if self._journal is not None:
            self._journal.write("E", time.time(), 0, stem)
        return True

    def _take_file(self, path: str, stem: str, lock: bool) -> None:
        """One file off the disk, its checksum file with it: left behind, it would speak against the next file of that name. Or, ``lock``,
        both under a name nobody reads, beside where they stood; one that is there already is not written over. A locked file counts
        against the cap and is the first to go when room is needed, as every file of an earlier rule. Caller holds ``_lock``."""
        from flliper.srt.mem_cache.hicache_storage import L3_CSUM_SUFFIX

        to = None
        if lock:
            st, n = os.stat(path), 0
            while os.path.exists(to := os.path.join(os.path.dirname(path), (name := _l3_rule.locked(stem, n)) + ".bin")):
                n += 1
            os.rename(path, to)
            size = self._allocated_size(st)
            if self._journal is not None:
                self._journal.write("C", st.st_mtime, size, name)
            if self._eviction_enabled:
                self._lru[name] = size
                self._lru.move_to_end(name, last=False)
                self._total_bytes += size
                self._old_stems[name] = None
        else:
            os.remove(path)
        try:
            if to is None:
                os.remove(path + L3_CSUM_SUFFIX)
            else:
                os.rename(path + L3_CSUM_SUFFIX, to + L3_CSUM_SUFFIX)
        except FileNotFoundError:
            pass                                                           # (a small page has none)
        except OSError as e:
            logger.warning("FORMHP-POOL-REBUILD: the checksum file of %s stays: %s", stem, e)

    def _evict_one_lru_locked(self, only_stem: Optional[str] = None, force: str = "") -> Tuple[str, int]:
        """Evict the single oldest evictable LRU entry. Caller holds _lock. ``force`` (:meth:`drop_named`): ``only_stem`` goes
        whatever protects it, a write in flight alone is still waited for; "drop" = off the disk, "lock" = out of reading.

        The shared pop / skip-pending / unlink / ``_total_bytes`` step driven by
        `_evict_while`. Returns ``(outcome, freed_bytes)``:

        - ``("evicted", n)``: oldest entry dropped from the index; ``n`` disk
          bytes reclaimed (0 if the file was already gone).
        - ``("skipped", 0)``: oldest entry is an in-flight write; re-pinned at MRU
          so the writer is not evicted out from under itself.
        - ``("stop", 0)``: nothing evictable (empty index) or the unlink failed
          (entry re-pinned at LRU); the caller should stop its eviction loop.
        """
        if not self._lru:
            return "stop", 0
        if only_stem is not None:   # L3ANCHOR-1102: a surplus anchor taken ahead of the LRU order
            evict_stem = only_stem
            evict_size = self._lru.pop(only_stem)
        else:
            evict_stem, evict_size = self._lru.popitem(last=False)  # oldest
        if evict_stem in self._pending_writes:
            # Keep in-flight reservations; their file isn't committed yet.
            self._lru[evict_stem] = evict_size
            return "skipped", 0
        if evict_stem in self._foreign_indexed:
            # MUST_FIX 4: THE SIBLING GROUP'S PAGE. It is in this index
            # because the canonical suffix is shared, and the census sorts
            # oldest-mtime-first, so on a Weg-2 store these sort FIRST and an
            # unguarded loop would unlink the handback carrier's payload --
            # pages P wrote for D to load, while P's own ``_total_bytes`` still
            # counted them (a phantom cap on one side, a lost handback on the
            # other; the boot of record already carries 13
            # ``W53_PdFlipStoreHandbackFailed``). Counted against the cap, never
            # freed here. Same skip-and-repin a pin gets, so a directory that
            # is ALL the sibling's exhausts the caller's attempt budget and the
            # caller learns the space is not there instead of looping.
            self._lru[evict_stem] = evict_size
            return "skipped", 0
        if not force and self._pinned(evict_stem):
            # A pinned page belongs to a conversation checkpoint that
            # paid to keep it. Same skip-and-repin an in-flight write gets, and
            # deliberately so: a store whose entries are ALL pinned cannot spin
            # here -- it exhausts the caller's attempts and the caller learns
            # the space is not there, rather than looping forever.
            self._lru[evict_stem] = evict_size
            return "skipped", 0
        _old = self._is_old(evict_stem)
        _book = None if _old else self._anchor_book     # nobody resumes on a file of an earlier rule: no protection, and its going says nothing about the new one beside it
        _leaf_victim = False
        if (_book is not None and only_stem is None and ".mamba" not in evict_stem
                and self._KV_STEM_RE.match(evict_stem) and _book.rule_page_held(evict_stem[:64])):
            # RULE HOLD (best effort: the pages the book sampled along each protected anchor's path + its end page): the KV pages of a protected path go AFTER unprotected KV in the LRU order
            self._lru[evict_stem] = evict_size
            self._rule_skipped_run += 1
            _book.rule_stats["page_skips"] += 1
            return "skipped", 0
        if _book is not None and ".mamba" in evict_stem and not force:
            _k = _ap_key(evict_stem)
            if _book.hard_protected(_k):
                # L3ANCHOR-1102: the deepest anchor of a request RUNNING or QUEUED in the scheduler -- the only hard
                # protection. Same skip-and-repin a pin gets.
                self._lru[evict_stem] = evict_size
                self._anchor_skips += 1
                return "skipped", 0
            if (getattr(self, "_evict_kind_now", None) not in ("dead", "capped", "orphan", "share_rule") and _book.rule_held(_k)):
                # RULE HOLD (hf7d6): an anchor the TREE keeps as a rule role (N-1 / end node / backup / the running round's chunk anchor) is skipped like a running request's anchor; dead anchors (their KV prefix is gone)
                # and the tree's own takes go before it, the last-resort pass (``_rule_pass_open``) takes the oldest session's lowest role first
                self._lru[evict_stem] = evict_size
                self._anchor_skips += 1
                self._rule_skipped_run += 1
                _book.rule_stats["skips"] += 1
                return "skipped", 0
            if only_stem is None and _book.protected(_k):
                if not self._anchor_soft_off:
                    # a LEAF (the deepest anchor of its path): passed over while anything else is evictable; the
                    # leaf pass (``_anchor_soft_off``) takes them by LRU when nothing else is left
                    self._lru[evict_stem] = evict_size
                    self._anchor_skips += 1
                    _book.leaf_protected_skips += 1
                    return "skipped", 0
                _leaf_victim = True
        if self._pair_evict and not force:
            twin = _sidecar_kv_twin(evict_stem)
            if twin is not None and self._kv_twin_on_disk_locked(twin):
                # L3-PAIR (30.09., NF y3u 5bedac26f1, pdflip-0-5): the QSA index
                # page is worth nothing without its KV page and the KV page
                # nothing without it (batch_exists_v2 takes it ALL_PAGES). The
                # two files kept separate recencies -- a KV rewrite or read
                # moved the KV page, never its index page (store index at the
                # attach: QSA at position 46 of 174419, KV at
                # 139279) -- so D's owner unlinked 8 index pages
                # whose KV pages stayed, D's resume capped at 47 of 1996 pages,
                # W50 midstream, P re-prefilled 127813 tokens (32.49 s).
                # Same skip-and-repin as a pin: the index page leaves in the
                # step that unlinks its KV page (_unlink_pair_sidecars_locked).
                self._lru[evict_stem] = evict_size
                self._pair_deferred += 1
                return "skipped", 0
            if twin is not None and self._pair_l2_keep_locked(evict_stem, twin):
                # EVICT-SPILL 1110 F0 (route A, boot 7xc3c, evict-spill-prep-1110.md 2d): the KV page of this index file is not on
                # disk YET but lives COMPLETE in L2 (the write-behind writes the index BEFORE the KV page, so the index is the older
                # file) while the index's own L2 slot is gone (the S109d clock freed it once the file was on L3). Evicting it here
                # leaves the KV page without its index in BOTH tiers: the pair rule can never write it (``unpairable``). Same
                # skip-and-repin as above; 9.1k such pages (58 % of the KV arena) stood on the dead set.
                self._lru[evict_stem] = evict_size
                self._pair_l2_deferred += 1
                self._pair_l2_kept_bytes += int(evict_size)
                return "skipped", 0
        if not force and not self._out_of_index_locked(evict_stem):
            self._lru[evict_stem] = evict_size
            return "skipped", 0
        # The INJECTED resolver, not a flat join: this backend hands the
        # evictor `path_for_stem=self._existing_path`, which knows the sharded
        # layout. A flat join here misses the file, `os.remove` fails, the
        # entry leaves the LRU and the bytes stay on disk -- the cap silently
        # stops holding. Line 466 already stats through the same resolver;
        # these two must not disagree.
        tensor_path = self._path_for_stem(evict_stem)
        try:
            try:
                _mtime = os.stat(tensor_path).st_mtime   # L3-EVICT-FILE: the victim's age
            except OSError:
                _mtime = None
            if force:
                self._take_file(tensor_path, evict_stem, force == "lock")
            else:
                os.remove(tensor_path)
                _drop_checksum(tensor_path, evict_size)
            freed = evict_size
            self._note_evicted_file(evict_stem, evict_size, _mtime)
            _p0d_note_evict(_mtime, evict_stem, evict_size)
            if _book is not None and ".mamba" not in evict_stem and _ap_dead_on():
                # P0E invariant I2 (cascade): a KV / index page left the store -- the anchors standing on it can no longer continue
                _pg = evict_stem.partition(".")[0] if "." in evict_stem.partition("_")[0] else evict_stem.partition("_")[0]
                if len(_pg) == 64 and self._anchor_book.page_gone(_pg):
                    self._anchor_book_cascade_seen = True
            _idx = getattr(self, "l3_index", None)
            if _idx is not None:
                try:
                    _idx.remove([evict_stem])  #
                except Exception:  # noqa: BLE001
                    pass
            if self._on_evict is not None:
                self._on_evict(evict_stem)
            if _book is not None and ".mamba" in evict_stem:
                if _leaf_victim:
                    self._anchor_book.leaf_evicted += 1
                    self._anchor_leaf_evicted += 1
                    if self._anchor_leaf_evicted <= 64 or self._anchor_leaf_evicted % 16 == 0:
                        _r = self._anchor_book._recs.get(_ap_key(evict_stem))
                        logger.warning(
                            "L3ANCHOR LEAF-EVICT n=%d stem=%s depth=%s age_s=%s bytes=%d (the store was full and held "
                            "nothing else evictable: the deepest anchor of a path with the oldest last access went; "
                            "no running/queued request's anchor is ever taken)", self._anchor_leaf_evicted, evict_stem,
                            getattr(_r, "depth", "?"), "%.0f" % (time.time() - _r.t) if _r is not None else "?",
                            int(evict_size))
                self._anchor_book.forget(_ap_key(evict_stem))
            if self._journal is not None:
                self._journal.write("E", time.time(), evict_size, evict_stem)
        except FileNotFoundError:
            freed = 0  # file already gone; still drop the stale index entry
            _drop_checksum(tensor_path, evict_size)
            if _book is not None and ".mamba" in evict_stem:
                self._anchor_book.forget(_ap_key(evict_stem))
            if self._on_evict is not None:
                self._on_evict(evict_stem)
            if self._journal is not None:
                self._journal.write("E", time.time(), evict_size, evict_stem)
        except OSError as e:
            logger.warning(f"HiCacheFile eviction failed for {evict_stem}: {e}")
            self._in_index_locked(evict_stem)
            self._lru[evict_stem] = evict_size
            self._lru.move_to_end(evict_stem, last=False)
            return "stop", 0
        self._total_bytes -= evict_size
        self.kept.pop(evict_stem, None)
        if _old:
            self._old_stems.pop(evict_stem, None)
            self.old_evicted += 1
            if self.old_evicted <= 4 or self.old_evicted % 4096 == 0:
                logger.info("L3-OLD-RULE EVICT n=%d stem=%s bytes=%d left=%d (a file from before the present rule for what a page holds: never read, the first to go when room is needed)",
                            self.old_evicted, evict_stem, int(evict_size), len(self._old_stems))
        if self._pair_evict and not force:
            freed += self._unlink_pair_sidecars_locked(evict_stem)
        return "evicted", freed

    def _in_index_locked(self, stem: str) -> None:
        if getattr(self, "l3_index", None) is not None:
            try:
                self.l3_index.add([stem])
            except Exception:  # noqa: BLE001 -- the index is an accelerator: the file is asked of the disk
                pass

    def _out_of_index_locked(self, stem: str) -> bool:
        """FORMHP-L2-ROOM: a page goes out of the index first, off the disk after it. Whoever gives a page's place in host RAM away asks the index whether the disk has it. The file went first and the index a moment
        later, and for that moment the answer was yes and the page nowhere. The other half: he names the page before he asks (``l3_secured.verify_candidates``); here it is asked behind the index whether it is named.
        -> False: somebody relies on this file now, it stays and is listed. Its turn comes when it is the oldest once more. Caller holds ``_lock``."""
        relied = self._relied_on if self._relied_on is not None else lambda _stem: False
        if relied(stem):
            return False
        if getattr(self, "l3_index", None) is not None:
            try:
                self.l3_index.remove([stem])
            except Exception:  # noqa: BLE001 -- an index that cannot be written: as before, the file decides
                pass
        if not relied(stem):
            return True
        self._in_index_locked(stem)
        return False

    def _pair_l2_keep_locked(self, qsa_stem: str, kv_stem: str) -> bool:
        """EVICT-SPILL 1110 F0: True = the index file ``qsa_stem`` must stay in L3 because its KV page ``kv_stem`` is COMPLETE in an L2 arena
        of this process and the index page itself is NOT (nothing else would ever give the KV page its index again). One injected
        lookup of two stems (C header reads of the shared arena, no I/O, no Python lock -- the same contract as ``_anchor_alive_l2``);
        no resolver, an unreadable answer or any exception = no protection (the rule as before F0). Caller holds _lock."""
        fn = self._pair_l2_live
        if fn is None:
            return False
        try:
            live = fn([kv_stem, qsa_stem])
            return bool(live[0]) and not bool(live[1])
        except Exception:  # noqa: BLE001 - no answer is no protection, the old path
            return False

    def _pair_l2_fe_flush(self) -> None:
        """Book what F0 kept since the last flush into FEATURE-EFFECT ``l3pair-l2keep`` (once per eviction run, never per victim)."""
        cur = (self._pair_l2_deferred, self._pair_l2_kept_bytes)
        if cur == self._pair_l2_booked:
            return
        d = (cur[0] - self._pair_l2_booked[0], cur[1] - self._pair_l2_booked[1])
        self._pair_l2_booked = cur
        try:
            from flliper.srt import feature_effect as _fe

            l2keep_fe_register(_fe)
            _fe.count("l3pair-l2keep", "kept", d[0])
            _fe.count("l3pair-l2keep", "kept_bytes", d[1])
        except Exception:  # noqa: BLE001 - an instrument
            pass

    def _kv_twin_on_disk_locked(self, kv_stem: str) -> bool:
        """Is the KV page of a sidecar victim still on disk? This owner's index
        first; a KV page only the sibling group indexes (or one written after
        this owner's attach) is asked of the file itself. Caller holds _lock."""
        if kv_stem in self._lru:
            return True
        try:
            return os.path.exists(self._path_for_stem(kv_stem))
        except Exception:  # noqa: BLE001 - no answer is no protection, the old path
            return False

    def _unlink_pair_sidecars_locked(self, kv_stem: str) -> int:
        """L3-PAIR: unlink the ALL_PAGES sidecars of a KV page this step just
        unlinked -- the same bookkeeping as a victim (index, L3 index,
        on_evict, journal ``E``, bytes). Skips what a victim would skip: an
        in-flight write, the sibling group's page, a pinned page. Returns the
        bytes freed. Caller holds _lock."""
        freed = 0
        for tw in _kv_sidecar_twins(kv_stem):
            size = self._lru.get(tw)
            if size is None or tw in self._pending_writes or tw in self._foreign_indexed:
                continue
            if self._pinned(tw):
                continue
            if self._pair_l2_keep_locked(tw, kv_stem):
                # EVICT-SPILL 1110 F0 (route B): the KV file left L3 but its page is still COMPLETE in L2 (S109-A5 marks it new
                # again, the write-behind copies it back) and the index page is not: the index file stays, or the page is unpairable
                self._pair_l2_deferred += 1
                self._pair_l2_kept_bytes += int(size)
                continue
            if not self._out_of_index_locked(tw):
                continue
            try:
                _tp = self._path_for_stem(tw)
                try:
                    _mt = os.stat(_tp).st_mtime
                except OSError:
                    _mt = None
                os.remove(_tp)
                freed += size
                self._note_evicted_file(tw, size, _mt)   # L3-EVICT-FILE (with its KV page)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(f"HiCacheFile pair eviction failed for {tw}: {e}")
                self._in_index_locked(tw)
                continue
            del self._lru[tw]
            _idx = getattr(self, "l3_index", None)
            if _idx is not None:
                try:
                    _idx.remove([tw])  #
                except Exception:  # noqa: BLE001
                    pass
            if self._on_evict is not None:
                self._on_evict(tw)
            if self._journal is not None:
                self._journal.write("E", time.time(), size, tw)
            self.kept.pop(tw, None)
            self._total_bytes -= size
            self._pair_with_kv += 1
        return freed

    def _pair_report(self) -> None:
        """One line when the L3-PAIR counters moved since the last one (rides
        the eviction reports' rate limit)."""
        self._pair_l2_fe_flush()
        cur = (self._pair_deferred, self._pair_with_kv, self._pair_l2_deferred)
        if not self._pair_evict or cur == self._pair_logged:
            return
        self._pair_logged = cur
        logger.info(
            "L3-PAIR EVICT deferred=%d with_kv=%d pair_l2_deferred=%d pair_l2_kept_mib=%.1f (the QSA index page of a KV page on disk "
            "is never the victim; it is unlinked in the step that unlinks its KV page -- "
            "FLLIPER_HICACHE_L3_SIDECAR_PAIR_EVICT; pair_l2_deferred: the index page of a KV page that is COMPLETE in L2 while "
            "the index page is not, kept in L3 -- F0 of EVICT-SPILL 1110)", cur[0], cur[1], cur[2],
            float(self._pair_l2_kept_bytes) / 1048576.0,
        )

    def _note_evicted_file(self, stem: str, size: int, mtime) -> None:
        """ZERO-ANCHOR 1015 (pdflip-40-179 / pdflip-5-52, boot 133855): the L3 LRU
        took files of a parked span between its demote and its resume, and the
        log could not name one of them -- ``EVICTION-BG reclaimed 8265510912 B``
        is a sum. One line per evicted file (stem, component, age, reason, run),
        capped per run (``FLLIPER_HICACHE_L3_EVICT_FILE_LOG``, default 64; 0 =
        off), the rest counted in the run's ``L3-EVICT-FILE SUMMARY``."""
        try:
            n = self.__dict__.get("_evict_file_run_n", 0) + 1
            self._evict_file_run_n = n
            cap = int(os.environ.get("FLLIPER_HICACHE_L3_EVICT_FILE_LOG", "64") or 0)
            if cap <= 0 or n > cap:
                return
            if not self._evict_file_window_admits(cap):
                return
            age = -1.0 if mtime is None else max(0.0, time.time() - float(mtime))
            comp = "kv"
            for tag in (".qsa_indexer", ".mamba", ".draft"):
                if tag in stem:
                    comp = tag[1:]
                    break
            # formhp-evictwhy-1129: a take by a RULE (the tree's anchor cap, the path cap, a dead / surplus / orphan anchor: ``_evict_kind_now``)
            # is named as such. Before, it printed the reason of the LAST ``_evict_while`` run, whatever that was: boot ..._e57d83bbba_1129_122356
            # read ``comp=mamba ... age_s=25 why=min_free`` 62 times with 247 GiB free on the filesystem (min_free = 32 GiB) -- the capped anchors
            # of the path rule, labelled as a disk that ran out of room.
            _kind = self.__dict__.get("_evict_kind_now")
            _why = ("rule:%s" % _kind) if _kind else self.__dict__.get("_evict_why", "?")
            logger.info("L3-EVICT-FILE stem=%s comp=%s bytes=%d age_s=%.0f why=%s run=%d n=%d (an L3 "
                        "file left the store; capped at %d per run)", stem, comp, int(size), age,
                        _why, self.__dict__.get("_evict_run_id", 0), n, cap)
        except Exception:  # noqa: BLE001 - an instrument never stops an eviction
            pass

    def _evict_file_window_admits(self, cap: int) -> bool:
        """STOREREAD-1023: the per-run cap of the L3-EVICT-FILE lines did not hold on boot 15 of the 27B duo line
        (``..._1023_114625``, P PP0): the background evictor's batches end after ONE victim whenever a thread waits
        for the index lock (D-HEALTH 10.10.), so its runs were 1-8 files long and every file got its line -- 408438
        lines, 2-4.4k per second, each formatted and written on a thread of the rank
        process that also runs the scheduler and the L3 reads (one GIL). The journal's ``E`` line names every evicted
        file anyway. Now also at most ``cap`` lines per ``FLLIPER_HICACHE_L3_EVICT_FILE_LOG_WINDOW_S`` (default 10 s,
        0 = per run only, as before); the suppressed count is named once per window."""
        try:
            win = float(os.environ.get("FLLIPER_HICACHE_L3_EVICT_FILE_LOG_WINDOW_S", "10") or 0)
        except ValueError:
            win = 10.0
        if win <= 0:
            return True
        now = time.monotonic()
        t0 = self.__dict__.get("_evict_file_win_t0")
        if t0 is None or now - t0 >= win:
            sup = self.__dict__.get("_evict_file_win_sup", 0)
            if sup:
                logger.info("L3-EVICT-FILE WINDOW suppressed=%d in the last %.1f s (at most %d lines per %.0f s; "
                            "the journal's E lines name every evicted file -- FLLIPER_HICACHE_L3_EVICT_FILE_LOG_WINDOW_S)",
                            sup, now - t0, int(cap), win)
            self._evict_file_win_t0 = now
            self._evict_file_win_n = 0
            self._evict_file_win_sup = 0
        if self.__dict__.get("_evict_file_win_n", 0) >= int(cap):
            self._evict_file_win_sup = self.__dict__.get("_evict_file_win_sup", 0) + 1
            return False
        self._evict_file_win_n = self.__dict__.get("_evict_file_win_n", 0) + 1
        return True

    def _evict_while(self, should_continue, why: str = "cap") -> int:
        """Evict oldest non-pending entries while ``should_continue(reclaimed)``.

        ``should_continue`` is passed the disk bytes reclaimed so far and returns
        whether to keep evicting. In-flight writes are skipped; the loop is bounded
        so it can't spin once every remaining entry is pending. Caller holds _lock.
        Returns the total disk bytes reclaimed.
        """
        reclaimed = 0
        attempts_left = len(self._lru)
        # L3-EVICT-FILE: one run = one call; its per-file lines are capped
        self._evict_why = why
        self._pot_passed = 0
        self._evict_run_id = self.__dict__.get("_evict_run_id", 0) + 1
        self._evict_file_run_n = 0
        _l2d0 = self._pair_l2_deferred
        try:
            return self._evict_while_impl(should_continue, reclaimed, attempts_left)
        finally:
            self._pair_l2_fe_flush()
            _n = self.__dict__.get("_evict_file_run_n", 0)
            try:
                _cap = int(os.environ.get("FLLIPER_HICACHE_L3_EVICT_FILE_LOG", "64") or 0)
            except ValueError:
                _cap = 64
            if _cap > 0 and _n > _cap:
                logger.info("L3-EVICT-FILE SUMMARY run=%d why=%s files=%d logged=%d suppressed=%d pair_l2_deferred=%d",
                            self._evict_run_id, why, _n, _cap, _n - _cap, self._pair_l2_deferred - _l2d0)

    def _evict_while_impl(self, should_continue, reclaimed: int, attempts_left: int) -> int:
        self._rule_skipped_run = 0
        self._pass_stopped = False
        reclaimed = self._evict_pass_locked(should_continue, reclaimed, attempts_left)
        if (self._anchor_book is not None and self._lru and not self._anchor_soft_off
                and self._anchor_skips_run > 0 and should_continue(reclaimed)):
            # L3ANCHOR-1102 leaf pass: nothing else was evictable and the cap still asks for room -- a write is never
            # refused for an anchor: the leaves go by LRU (oldest last access first); a running/queued request's
            # anchor stays (hard protection in ``_evict_one_lru_locked``)
            self._anchor_soft_off = True
            try:
                reclaimed = self._evict_pass_locked(should_continue, reclaimed, len(self._lru))
            finally:
                self._anchor_soft_off = False
        if (self._anchor_book is not None and self._lru and self._rule_skipped_run > 0 and not self.__dict__.get("_pass_stopped", False)
                and should_continue(reclaimed)):
            # RULE HOLD last resort (hf7d6): the cap still asks for room and everything unprotected is gone. A NEW write is never refused for an OLDER protected anchor: the OLDEST session that protects a file gives up
            # its lowest role (chunk, backup, end node, N-1 last), the pass runs again. A2 (review 12.11.): never after a "stop" (the unlink failed -- releasing protection would not bring room), only keys that are
            # protected now and hold a file (``release_oldest_rule_step``), and the loop ends as soon as a step brings no bytes: every step is a full LRU run under the evictor lock, which the scheduler's ack waits for.
            book = self._anchor_book
            for _step in range(32):
                st = book.release_oldest_rule_step()
                if st is None:
                    break
                n_rel = self.__dict__["_rule_release_n"] = self.__dict__.get("_rule_release_n", 0) + 1
                if n_rel <= 16 or n_rel % 64 == 0:
                    logger.info("L3ANCHOR RULE-RELEASE n=%d session=%s role=%s keys=%d bytes=%d (the cap needs room and no unprotected anchor / KV page is left: the OLDEST protected session gives up its lowest role first -- "
                                "chunk, backup, end node, N-1 last; a new write is not refused for an older protected anchor)", n_rel, st[0][:16], st[1], st[2], st[3])
                before = reclaimed
                self._anchor_soft_off = True      # the released anchor may be a leaf; nothing else is left to take first
                try:
                    reclaimed = self._evict_pass_locked(should_continue, reclaimed, len(self._lru))
                finally:
                    self._anchor_soft_off = False
                if not should_continue(reclaimed) or self.__dict__.get("_pass_stopped", False) or reclaimed <= before:
                    break
        return reclaimed

    def _evict_pass_locked(self, should_continue, reclaimed: int, attempts_left: int) -> int:
        self._anchor_skips_run = 0
        while self._lru and attempts_left > 0 and should_continue(reclaimed):
            outcome = None
            if self._old_stems:       # FORMHP-END-ANCHOR: before any file somebody may still read
                outcome, freed = self._evict_old_locked()
            if outcome is None and self._anchor_book is not None:
                _now = time.monotonic()
                if _now - self._anchor_pruned_at > 60.0:   # ghosts (a claim that never landed) must not make a parent look superseded
                    self._anchor_pruned_at = _now
                    self._anchor_book.prune_unbound()
                    self._anchor_book.release_stale_prefetch()   # a prefetch pin past its prefetch timeout (review 54)
                # L3ANCHOR-1102: a SURPLUS anchor (one of two within a spacing on its path) goes before any LRU
                # victim -- 115 MB of cap for a restore point the path does not need, against KV pages that break
                # a prefix when they go
                _sv = self._anchor_book.pick_surplus(self._anchor_present_locked)
                if _sv is not None:
                    self._evict_kind_now = "surplus"   # INSTRUMENT: a surplus anchor (pick_surplus) goes before the LRU victim
                    try:
                        outcome, freed = self._evict_one_lru_locked(only_stem=_sv)
                    finally:
                        self._evict_kind_now = None
                    if outcome == "evicted":
                        self._anchor_surplus += 1
                    else:
                        outcome = None   # not takeable after all (unlink failed / skipped): the LRU order decides
                if outcome is None:
                    # P0D Fix 2: an anchor beyond the per-path cap / the share of the cap goes next (see _excess_victim_locked)
                    outcome, freed = self._policy_evict_one_locked()
            if outcome is None:
                _sk0 = self._anchor_skips
                if self._anchor_book is not None and (self._anchor_census_cache or (0, {}))[1].get("dead_n", 0) > 0:
                    try:   # P0E instrument: a plain-LRU victim although a dead anchor is known (Soll 0)
                        from flliper.srt import feature_effect as _fe

                        _fe.count("p0d-dead", "lru_while_dead")
                        _fe.observe("p0d-dead", 1.0)
                    except Exception:  # noqa: BLE001
                        pass
                outcome, freed = self._next_locked()
                if self._anchor_skips != _sk0:
                    self._anchor_skips_run += 1
            if outcome == "stop":
                self._pass_stopped = True      # an unlink failed / the store cannot give room now: no last-resort release for it (A2)
                break
            if outcome == "none":              # (what is left goes on: :meth:`_next_locked`)
                break
            if outcome == "skipped":
                attempts_left -= 1
                continue
            # An entry left the index; reset the skip budget and bank the bytes.
            reclaimed += freed
            attempts_left = len(self._lru)
        return reclaimed

    def _bg_evict_high_mark_locked(self) -> int:
        """EVICT_OFFPATH wake mark: halfway between cap x ratio and the cap."""
        low = int(self.max_size_bytes * self.eviction_ratio)
        return low + (self.max_size_bytes - low) // 2

    def _kick_bg_evictor_locked(self) -> None:
        """EVICT_OFFPATH: wake (and on first use start) the background evictor. Caller holds ``_lock``."""
        if self._bg_evict_thread is None or not self._bg_evict_thread.is_alive():
            self._bg_evict_thread = threading.Thread(
                target=self._bg_evictor_loop, name="l3_evictor", daemon=True)
            self._bg_evict_thread.start()
        self._bg_evict_event.set()

    @property
    def _bg_paused(self) -> bool:
        return any(v > 0 for v in self._bg_holds.values())

    def pause_background_eviction(self, timeout: Optional[float] = None, reason: str = "walk") -> bool:
        """NF review 2: stop the background evictor at a batch boundary and wait until it is parked.

        Called at the sleep entry BEFORE the dormant marker (the sleeping group must not unlink on a store its
        sibling is about to own -- ``rescan``'s docstring rules out two owners evicting at once) and at the start
        of ``rescan``/``clear`` (their walk / journal read run without ``_lock`` and must not see a file vanish
        between snapshot and install). Returns True once no batch runs. No-op (True) without the thread.
        """
        with self._bg_cv:
            if reason == "dormant":
                self._bg_holds["dormant"] = 1
            else:
                self._bg_holds[reason] = self._bg_holds.get(reason, 0) + 1
            self.leave_off()
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._bg_busy:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._bg_cv.wait(left)
        return True

    def resume_background_eviction(self, reason: str = "walk") -> None:
        """NF review 2/3: lift ONE hold of ``reason`` (``"dormant"`` clears the sleep hold -- only the wake rescan
        does that); the evictor runs again once no hold is left, re-kicked when the directory is still past the
        wake mark, since a kick during the pause may have been consumed."""
        with self._bg_cv:
            was = self._bg_paused
            if reason == "dormant":
                self._bg_holds.pop("dormant", None)
            elif self._bg_holds.get(reason, 0) > 0:
                self._bg_holds[reason] -= 1
            now_free = was and not self._bg_paused
            self._bg_cv.notify_all()
        if now_free and self._evict_offpath and self._bg_evict_thread is not None:
            with self._lock:
                if self.max_size_bytes > 0 and self._directory_bytes_locked() > self._bg_evict_high_mark_locked():
                    self._kick_bg_evictor_locked()

    def pause_for_sleep(self, timeout: float = 10.0) -> None:
        """NF review 3 (B): the SLEEP hold, before the dormant marker. Without the background thread a no-op; with
        it, a drain that does not complete within ``timeout`` is a NAMED stop (:class:`PdFlipL3EvictorPauseRefused`)
        -- the group must not go dormant while its evictor may still unlink on the store its sibling takes over."""
        if self._bg_evict_thread is None:
            with self._bg_cv:
                self._bg_holds["dormant"] = 1  # a later first kick parks at once
            return
        if not self.pause_background_eviction(timeout=timeout, reason="dormant"):
            raise PdFlipL3EvictorPauseRefused(
                f"W-L3E PdFlipL3EvictorPauseRefused: the background L3 evictor on {self.file_path!r} did not park "
                f"within {timeout:.1f} s at the sleep entry (a batch still unlinking); the group does not go "
                f"dormant with its evictor live on the store the sibling group owns next"
            )

    def _shares_a_pot(self) -> bool:
        return bool(_l3_pot.limit()) and self._eviction_enabled and self._writes_shared_keys and self.max_size_bytes > 0 and self._l3p_persistent()

    def join_pot(self) -> bool:
        """FLLIPER_L3_POT_GB (formhp_l3d_pot): the stores of all models in one folder share a limit. From now on this store's cap is what the others leave it, room is made there as well while their servers do not run, and what goes next, there or
        here, is what nobody has used for the longest time, in whole sections. For the one owner of a store's index; the background evictor does it, so no writer waits for it. -> is it so?"""
        if not self._shares_a_pot():
            return False
        from flliper.srt.mem_cache.storage.file import by_age, l3d_native

        if l3d_native.lib() is None:
            logger.warning("%s %s stays by itself, with the cap it was given: %s", _l3_pot.MARK, self.file_path, l3d_native.failure())
            self.set_limits(max_size_bytes=self._cap_given)
            return False
        stop = _l3_pot.Stop()                                            # (for this folder as for the others: that of a model with a file for every token has millions of them)
        self._pot, self._ratio_given = _l3_pot.Pot(by_age.OwnFiles(self, l3d_native, stop), stop), self.eviction_ratio
        with self._lock:
            self._kick_bg_evictor_locked()                               # (the first look: until then nothing is written)
        return True

    def leave_off(self, for_good: bool = False) -> None:
        """Whoever makes room for this store in another one leaves off between two files: the group goes to sleep, or (``for_good``) the server ends."""
        self._pot_ended = self._pot_ended or for_good
        if self._pot is not None:
            self._pot.stop.set()

    def last_look(self, nbytes: int, seconds: float) -> None:
        """The server ends, and ``nbytes`` it still has to write do not fit: the oldest of all stores of the pot go for them, by the same rules as ever, as far as that is done within ``seconds``. On the thread of the last writes."""
        until = time.monotonic() + seconds
        if self._pot is None or seconds <= 0 or not self.pause_background_eviction(timeout=seconds, reason="the end") or time.monotonic() >= until:
            return
        self._pot_ended, self._pot_rests = False, 0.0
        try:
            self._pot_round((nbytes, until))
            with self._lock:
                self._evict_while(lambda _r: bool(self._pot_next) and self._directory_bytes_locked() + nbytes > self.max_size_bytes and time.monotonic() < until, why="the end")
        finally:
            self._pot_ended = True

    def _pot_round(self, last: Optional[Tuple[int, float]] = None) -> bool:
        """Before a run of the background evictor: room in the other stores, where what is there is older, what goes next here, and the cap that is left for this one. Never raises (``Pot.clear``). -> it is a start's, and everything
        fits: nothing goes. ``last``: (so many bytes are to be written, nobody looks any longer than until then) (:meth:`last_look`)"""
        pot = self._pot
        if pot is None or self._pot_ended or time.monotonic() < self._pot_rests:
            return False
        pot.stop.clear()
        if last is None and (self._pot_ended or self._bg_paused):        # (said while the line above ran)
            pot.stop.set()
        over = None if last is None else threading.Timer(max(0.0, last[1] - time.monotonic()), pot.stop.set)
        if over is not None:
            over.daemon = True
            over.start()
        with self._lock:
            cap, was, looks, late = self.max_size_bytes, self._directory_bytes_locked(), pot.own.looks, time.monotonic() - GOES_ON_S
        # The room this store keeps in front of its cap is a part of what all of them have, not of the cap: that is the whole pot at first, and a tenth of it would be conversations of a week. It is made once half of it is left
        # (:meth:`_bg_evict_high_mark_locked`) or in a pause, and never at a start: 277.5 of 280 GB lay there, and 8.7 of them would have gone before anybody had said a word
        room, wants = _l3_pot.headroom(_l3_pot.limit()), self._pot_wants
        pot.own.ahead, pot.own.next, self._pot_wants = {"start": 0, "pause": room}.get(wants, room // 2) if last is None else last[0], [], "write"
        _paths, _n, gives, _thinned = pot.clear()
        if over is not None:
            over.cancel()
        rested = [h for h, t in list(self._pot_used.items()) if t <= late] if pot.own.looks != looks else []
        for a in range(0, len(rested), 4096):                            # (their files have their times, and those say it from here on)
            with self._lock:
                for h in rested[a: a + 4096]:
                    if self._pot_used.get(h, late + 1) <= late:
                        del self._pot_used[h]
        with self._lock:
            self.max_size_bytes = max(1, pot.left, was - gives)
            self._clamp_max_size_to_fs()
            self.eviction_ratio = max(self._ratio_given, 1.0 - room / self.max_size_bytes)
            self._pot_next, self._pot_stays = deque(pot.own.next), None
            if self.max_size_bytes != cap:
                logger.info("%s the cap of %s %.1f -> %.1f GB: %.1f lie there, %.1f of them go", _l3_pot.MARK, self.file_path, cap / 1e9, self.max_size_bytes / 1e9, was / 1e9, gives / 1e9)
            return wants == "start" and not self._pot_next and was <= self.max_size_bytes

    def _next_locked(self) -> Tuple[str, int]:
        """The next file that goes when no rule of its own names one: what the pot has named, and behind that what comes next in its order; the oldest of this index where there is no pot. Caller holds ``_lock``.

        With a pot nothing goes by the index's own order: what stands first in it was written first, so it is the BEGINNING of a conversation, and what is left of that is worth nothing. Has all gone that was named, what is left goes on
        (:meth:`pot_use`, GOES_ON_S), has come since somebody looked, or is younger than something that lies elsewhere. Then nobody goes, ("none", 0), and what was to be written is not: the look that is asked for finds the oldest
        of all stores."""
        if not self._pot_next and self._pot is not None and not self._pot.may_give():
            self._pot_next.extend(self._pot.own.more())
        if not self._pot_next:
            if self._pot is None:
                return self._evict_one_lru_locked()
            own = self._pot.own
            return self._unseen_locked() if own.order is None and (own.blind or self._pot_ended and not self._pot.may_give()) else ("none", 0)
        now, fresh = time.time_ns(), int(GOES_ON_S * 1e9)
        while self._pot_next:
            if self._pot_passed >= POT_PASSES:                           # (more of them the next time: the lock is held, and somebody may wait for it)
                return "stop", 0
            turn, own, stem = self._pot_next.popleft()
            self._pot_passed += 1
            if turn == self._pot_stays or stem not in self._lru:         # (a state of the conversation is protected and stays, so does all that lies in front of it; or this one has gone with its page, or by another rule)
                continue
            if stem[:64] in self._pot_used:                              # (its conversation goes on, and what is new of it lies behind this one)
                continue
            if fresh and -10**9 <= now - own < fresh:                    # (a part of what is being written just now; the times given for a second lie in the last of its nanoseconds)
                continue
            try:
                if os.stat(self._path_for_stem(stem)).st_mtime_ns != own:  # (somebody has used it since)
                    continue
            except OSError:
                pass
            outcome, freed = self._evict_one_lru_locked(only_stem=stem)
            if outcome != "evicted":
                self._pot_kept[turn] = time.monotonic()
                if ".mamba" in stem:
                    self._pot_stays = turn
            self._pot_passed -= outcome == "evicted"
            return outcome, freed
        return "skipped", 0

    def _unseen_locked(self) -> Tuple[str, int]:
        """The same where nobody can look any more: the folder cannot be looked through, or the server ends and has never had to. A start puts the index into the order of the files' times, of a conversation the deepest section
        first, and that still holds for all that nobody has used since."""
        for _ in range(min(len(self._lru), POT_PASSES)):
            stem = next(iter(self._lru))
            if stem[:64] not in self._pot_used:
                return self._evict_one_lru_locked(only_stem=stem)
            self._lru.move_to_end(stem)
        return "none", 0

    def pot_in_use(self) -> Tuple[List[str], List[str], List[int]]:
        """For a look: the pages of the conversations used within GOES_ON_S, the states requests that are being answered go on from, and the turns of what was named within GOES_ON_S and did not go."""
        late, book = time.monotonic() - GOES_ON_S, self._anchor_book
        for turn, t in list(self._pot_kept.items()):
            if t <= late:
                self._pot_kept.pop(turn, None)
        return [h for h, t in list(self._pot_used.items()) if t > late], book.live_keys() if book is not None else [], list(self._pot_kept)

    def pot_use(self, path: Any) -> None:
        """A conversation has been used: [(tokens to the end of a node, the hashes of its pages)]."""
        if self._pot is not None:
            uses = dict.fromkeys((h for _depth, hashes in path for h in hashes or ()), time.monotonic())
            with self._lock:
                self._pot_used.update(uses)

    def _bg_evictor_loop(self) -> None:
        """EVICT_OFFPATH: bring the directory down to cap x ratio in batches of ``_BG_EVICT_BATCH`` victims.

        Each victim goes through the SAME ``_evict_one_lru_locked`` under the SAME ``_lock`` as before -- index,
        l3_index, on_evict and the journal ``E`` line change together with the unlink, so no reader is ever handed
        an index entry whose file this loop removed without it. The lock is dropped between batches, so a
        ``reserve()`` (the backup thread the #1068 RESET JOIN waits for) waits at most one batch.
        """
        while True:
            self._bg_evict_event.wait()
            self._bg_evict_event.clear()
            try:
                t0, reclaimed, before = time.monotonic(), 0, None
                looks, kept = self._pot.own.looks if self._pot is not None else 0, set(self._pot_kept)
                while True:
                    _pass_first.turn("evict", self._full_to_the_cap)
                    with self._bg_cv:
                        while self._bg_paused:
                            self._bg_cv.wait()
                        self._bg_busy = True
                    try:
                        step = None if before is None and self._pot_round() else self._bg_evict_batch(before)
                    finally:
                        with self._bg_cv:
                            self._bg_busy = False
                            self._bg_cv.notify_all()
                    if step is None:
                        break
                    before, got, stuck = step
                    reclaimed += got
                    if stuck:
                        break  # nothing evictable left (pending / sibling / pinned): the cap path names it
                    # D-HEALTH 10.10.: was time.sleep(0), after which this thread won the unfair lock back.
                    self._lock.handoff()
                if self._pot is not None and self._pot.own.looks != looks and self._pot.gave == 0 and not reclaimed and kept.issuperset(self._pot_kept):
                    self._pot_rests = time.monotonic() + POT_REST_S
                if before is None:
                    continue
                self._bg_evict_report(t0, reclaimed, before)
            except Exception as exc:  # noqa: BLE001 -- boot 230ao3: one report line killed the whole loop
                # L3EVICTOR-BG-1103: a failed ROUND (batch or report) is named and counted, the eviction loop
                # keeps running -- L3 must still come down to cap x ratio after an instrument hiccup. The
                # round already released its _bg_busy in the inner finally, so no pause/drain can stick here.
                self._bg_report_errors += 1
                logger.warning("HiCacheFile EVICTION-BG round on %r ended early (%s: %s); the loop keeps "
                               "evicting (bg_report_errors=%d)", self.file_path, type(exc).__name__,
                               str(exc)[:120], self._bg_report_errors)

    def _full_to_the_cap(self) -> Optional[str]:
        """FORMHP-L3-PASS-FIRST: then the next writer would have to delete in its own thread."""
        with self._lock:
            return "cap" if 0 < self.max_size_bytes <= self._directory_bytes_locked() else None

    def evict_ahead(self) -> bool:
        """In a pause: the directory comes down to cap x ratio although nobody has to have room yet (from a quarter of the way to the mark that wakes the evictor by itself), so a long prompt's pages find it free."""
        with self._lock:
            low = int(self.max_size_bytes * self.eviction_ratio)
            if not self._evict_offpath or self.max_size_bytes <= 0 or self._directory_bytes_locked() <= low + (self._bg_evict_high_mark_locked() - low) // 4:
                return False
            if self._pot is not None and not self._pot_wrote:            # (it has written nothing yet: what fits stays)
                return False
            self._pot_wants = "pause"
            self._kick_bg_evictor_locked()
            return True

    def _bg_evict_batch(self, before: Optional[int]):
        """One lock-held batch; None when the directory is at or under cap x ratio, else
        ``(before, reclaimed, stuck)``."""
        with self._lock:
            if self.max_size_bytes <= 0:
                return None
            target = int(self.max_size_bytes * self.eviction_ratio)
            cur = self._directory_bytes_locked()
            if before is None:
                before = cur
            if cur <= target and not self._pot_next:
                return None
            n, t_b, cut = [0], time.monotonic(), [False]

            def more(_r, n=n, target=target, t_b=t_b, cut=cut):
                n[0] += 1
                if n[0] > 1 and self._lock.waiting > 0:
                    # D-HEALTH 10.10.: a reserve()/commit() waits -- end the batch after this victim, not
                    # after the batch bound; handoff() then lets it in before the next batch.
                    cut[0] = True
                    return False
                return (n[0] == 1 or (n[0] <= _BG_EVICT_BATCH
                                      and time.monotonic() - t_b < _BG_EVICT_BATCH_S)) \
                    and (bool(self._pot_next) or self._directory_bytes_locked() > target)

            named = len(self._pot_next)
            got = self._evict_while(more, why="cap_bg")
            if not got and not cut[0] and len(self._pot_next) == named:
                self._pot_next.clear()                                  # (it has not come to one of them: the index is empty, or another rule wants its own first and gets nothing. Else this would never end)
            # A batch cut for a waiter has not shown that nothing is evictable.
            return before, got, (got == 0 and not cut[0] and not self._pot_next and self._directory_bytes_locked() > target)

    def _bg_evict_report(self, t0: float, reclaimed: int, before: int) -> None:
        with self._lock:
            self._bg_evict_runs += 1
            self._bg_evict_reclaimed += reclaimed
            after = self._directory_bytes_locked()
            now = time.monotonic()
            if (now - self._last_bg_evict_log) < _EVICT_LOG_INTERVAL_S:
                return
            self._last_bg_evict_log = now
        logger.info(
            f"HiCacheFile EVICTION-BG on {self.file_path!r}: reclaimed {reclaimed} B in "
            f"{(time.monotonic() - t0) * 1000:.0f} ms (batches <= {_BG_EVICT_BATCH} or {_BG_EVICT_BATCH_S * 1000:.0f} ms, off the reset-joined "
            f"threads); directory {before} -> {after} B toward cap {self.max_size_bytes} B x ratio "
            f"{self.eviction_ratio:.2f}; runs {self._bg_evict_runs}, total {self._bg_evict_reclaimed} B"
        )
        self._pair_report()
        self._anchor_report()

    def _evict_locked(self, needed_bytes: int, target: Optional[int] = None) -> None:
        """Evict LRU entries until DIRECTORY + needed <= cap*ratio.

        Caller holds _lock. The low-water mark is measured over the
        directory, so an owner sharing the store with a sibling stops where
        the physical fact says to stop rather than where its own subset does.
        THE VICTIMS ARE WHAT THIS OWNER WROTE, which is narrower than "what is
        in this index": under the canonical suffix the index also holds
        the SIBLING group's pages, and unlinking those would destroy the
        handback carrier (``_foreign_indexed``), just as unlinking a file
        outside the index would be the twin bookkeeping F7 removed. So the loop
        can end above the target with nothing left to evict, and that is
        precisely the state ``_refuse_cap_unholdable_locked`` names.
        """
        if self.max_size_bytes <= 0:
            return
        if target is None:
            target = max(0, int(self.max_size_bytes * self.eviction_ratio) - needed_bytes)
        before = self._directory_bytes_locked()
        reclaimed = self._evict_while(lambda _: self._directory_bytes_locked() > target)
        # EXECUTION PROOF AT INFO, not debug. On the boot of record the only
        # eviction-success line was ``logger.debug`` while the server ran at
        # log_level='info' (``grep -c DEBUG P.log`` = 0), so "0 reclaimed
        # lines" proved nothing about eviction and only something about the
        # log level -- the record had to report it as UNPROVEN. A run that
        # reclaimed NOTHING is the informative one and is printed too.
        now = time.monotonic()
        if (now - self._last_evict_log) < _EVICT_LOG_INTERVAL_S:
            self._evict_runs_suppressed += 1
            return
        self._last_evict_log = now
        suppressed = self._evict_runs_suppressed
        self._evict_runs_suppressed = 0
        logger.info(
            f"HiCacheFile EVICTION-RUN on {self.file_path!r}: reclaimed "
            f"{reclaimed} B toward target {target} B (cap {self.max_size_bytes} B "
            f"x ratio {self.eviction_ratio:.2f}, need {needed_bytes} B); "
            f"directory {before} -> {self._directory_bytes_locked()} B "
            f"= {self._total_bytes} B indexed here ({len(self._lru)} entries, "
            f"of which {self._foreign_indexed_bytes} B in "
            f"{len(self._foreign_indexed)} entries are the sibling group's and "
            f"were skipped, not freed) + {self._enforced_foreign_bytes} B under "
            f"a suffix this group does not scan + {self._staging_bytes} B "
            f"staging; {suppressed} further run(s) suppressed since the last line"
        )
        self._pair_report()
        self._anchor_report()
