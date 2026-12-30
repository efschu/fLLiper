"""formhp-majflt-1102 (strand 5): FEATURE-EFFECT ``cold_stream_major_faults`` -- the proof line for the chain
host RAM full -> swap -> page faults in the cold-expert store / arenas -> slow cold streaming (230al 23:08: a 10.4k-row prefill at ~1040 tok/s,
``FORMHP-ROUND cold_mean=231`` cold experts per layer, the host swapping at si/so ~6000 pages/s).

Per scheduler iteration (FORMHP-PFGAP ``begin`` -> the next ``begin``) the MAJOR page faults of this process (``getrusage(RUSAGE_SELF)
.ru_majflt``: every thread, the CPU-tier and stream workers included). Review 84 (3a): under ``event_loop_overlap`` the forward of pass N
runs mostly in iteration N+1 (``process_batch_result(N)`` after the launch of N+1), so iteration k's faults are booked to the PREVIOUS
pass's kind -- a prefill pass (PFGAP ``emit`` saw an extend, with its rows) or a decode pass; an idle iteration (no batch) is booked to
nothing (3c). Known limit: a batch the scheduler runs with overlap disabled (``is_disable_overlap_for_batch``) has its forward in its own
iteration -- for that one batch the shift books the neighbour. Decision-free; one getrusage per iteration.

  FEATURE-EFFECT name=cold_stream_major_faults metric=majflt_per_prefill_pass ... target=0 physics=unknown ... verdict=OK|IMPL_GAP
                 faults_per_krow_p50= faults_per_krow_p90= prefill_passes= prefill_rows_p50= pass_ms_p50= decode_faults= decode_passes=

Hypothesis: with the host swapping, a prefill pass that streams hundreds of cold experts takes thousands of major faults (each a disk read of
a swapped page); with the RAM waste removed (variant C, a truthful ledger) the count falls to ~0 and the pass to its uplink time. Target 0
(no page read back on the hot path); IMPL_GAP while a prefill pass faults; NO_DATA (exported -1, never OK) without a prefill pass in the
window (review 84 (3b): non-solo ranks, FLLIPER_FORMHP_PFGAP=0, a decode-only window). A major fault is a page read from disk: a swapped
anonymous page OR a file-backed page-in (the PLE safetensors mmap, the CPU store file) -- review 84 (3c); the line counts both.

nemochonk-1223: the line used to walk this process's page tables (/proc/self/smaps_rollup) at every window close: 165-193 ms a minute for the 21.6 GiB
of c13's TP0, 95 % of the table, on the scheduler thread. The kernel holds the process's mmap lock during the walk, one mapping at a time (the heap alone
is 5 GiB), so on another thread it would still stop an mmap / munmap / brk of the round. Now: ``swap_mib`` / ``pss_*_mib`` are the LAST walk's figures
with their age (``pss_age_s``; ``-`` = never measured), and a walk runs only on the FEATURE-EFFECT side thread while the scheduler loop is in its idle
quiet state, at most every ``PSS_EVERY_S`` (:func:`pss_collect`). Fresh at every close: ``rss_*_mib`` / ``vmswap_mib`` from /proc/self/status, counters
the kernel keeps anyway (no walk, no mmap lock)."""
from __future__ import annotations

import logging
import resource
import sys
import time
from typing import Any, Tuple

logger = logging.getLogger(__name__)

NAME = "cold_stream_major_faults"
_S = {"flt": None, "t": None, "cur": None, "prev": None}
_TH: dict = {}  # tid -> majflt at the last window close (formhp-majfltwho-1103)
#: nemochonk-1223: the page walk after this long in the idle quiet state, at most this often
PSS_QUIET_S = 3.0
PSS_EVERY_S = 300.0
#: the last walk's figures and when they were read; when a walk was last tried; since when the loop is quiet
_PSS: dict = {"v": {}, "t": None, "t_try": None, "quiet": None}


def thread_faults(top: int = 4) -> str:
    """formhp-majfltwho-1103: WHO takes the major faults -- the majflt delta per thread name since the last window close, from
    /proc/self/task/*/stat (field 12; the name from comm), the ``top`` largest as ``name:delta,...``. Once per window (~1-3 ms for
    ~150 threads), never per pass."""
    import os

    from flliper.srt import feature_effect as fe

    agg: dict = {}
    seen = {}
    try:
        for tid in os.listdir("/proc/self/task"):
            fe.breathe()   # nemochonk-1223: ~140 threads are ~2 ms of reads
            try:
                with open(f"/proc/self/task/{tid}/stat") as fh:
                    raw = fh.read()
                name = raw[raw.index("(") + 1: raw.rindex(")")]
                flt = int(raw[raw.rindex(")") + 2:].split()[9])   # field 12 (majflt): 10th after the state field
            except (OSError, ValueError, IndexError):
                continue
            seen[tid] = flt
            d = flt - _TH.get(tid, flt)
            if d > 0:
                agg[name] = agg.get(name, 0) + d
    except OSError:
        return "-"
    _TH.clear()
    _TH.update(seen)
    if not agg:
        return "-"
    return ",".join(f"{k.replace(' ', '_').replace(',', '_')}:{v}" for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:top])


def rollup_mib() -> dict:
    """formhp-majfltwho-1103: WHERE the pages are -- /proc/self/smaps_rollup Swap / Pss_Anon / Pss_File / Pss_Shmem in MiB (swapped
    anonymous + shmem pages vs file-backed resident pages); {} when unreadable. A walk over every page of the process: :func:`pss_collect` only."""
    out = {}
    try:
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                k, _, rest = line.partition(":")
                if k in ("Swap", "Pss_Anon", "Pss_File", "Pss_Shmem"):
                    out[k] = int(rest.split()[0]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return out


def status_mib() -> dict:
    """nemochonk-1223: VmSwap / RssAnon / RssFile / RssShmem of this process in MiB from /proc/self/status -- the kernel's own counters, tens of
    microseconds whatever the process holds; a shared page counts in full here, not by its share. {} when unreadable."""
    out = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                k, _, rest = line.partition(":")
                if k in ("VmSwap", "RssAnon", "RssFile", "RssShmem"):
                    out[k] = int(rest.split()[0]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return out


def _idle_quiet() -> bool:
    """The scheduler loop is in its idle quiet state (idle_sleeper: no request, no work, settled); False where no such loop runs."""
    m = sys.modules.get("flliper.srt.managers.scheduler_components.idle_sleeper")
    return bool(m is not None and m.quiet_now())


def pss_collect() -> bool:
    """nemochonk-1223, a FEATURE-EFFECT collector (~1 s): the page walk for ``swap_mib`` / ``pss_*_mib``, only on the side thread, only once the loop
    has been in its idle quiet state for ``PSS_QUIET_S``, at most every ``PSS_EVERY_S``. True = walked now."""
    from flliper.srt import feature_effect as fe

    if not fe.on_side():
        return False
    if not _idle_quiet():
        _PSS["quiet"] = None
        return False
    now, last = time.monotonic(), _PSS["t_try"]
    if _PSS["quiet"] is None:
        _PSS["quiet"] = now
    if now - _PSS["quiet"] < PSS_QUIET_S or (last is not None and now - last < PSS_EVERY_S):
        return False
    _PSS["t_try"] = now
    v = rollup_mib()
    if v:
        _PSS.update(v=v, t=time.monotonic())
    return True


def where_text() -> str:
    """The line's memory fields: the last walk's figures with their age, then this moment's counters; ``-`` = not measured, never a made-up number."""
    ru, st, t = _PSS["v"], status_mib(), _PSS["t"]
    n = lambda d, k: f"{d[k]:.0f}" if k in d else "-"  # noqa: E731
    age = "-" if t is None else f"{max(0.0, time.monotonic() - t):.0f}"
    return (f"swap_mib={n(ru, 'Swap')} pss_anon_mib={n(ru, 'Pss_Anon')} pss_file_mib={n(ru, 'Pss_File')} pss_shmem_mib={n(ru, 'Pss_Shmem')} "
            f"pss_age_s={age} vmswap_mib={n(st, 'VmSwap')} rss_anon_mib={n(st, 'RssAnon')} rss_file_mib={n(st, 'RssFile')} "
            f"rss_shmem_mib={n(st, 'RssShmem')} ")


def _majflt() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "majflt_per_prefill_pass", 0.0, None, cost="one_getrusage_per_pass", lower_is_better=True,
                        physics_src="none(a_count:_each_major_fault_is_a_page_read_from_disk:_swap_or_a_file-backed_mmap)", verdict_fn=_verdict)
            fe.add_collector(pss_collect)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    fk = f.samples.get("faults_per_krow", [])
    c = f.counters
    who = f"top_threads={thread_faults()} {where_text()}"
    extra = (who + f"faults_per_krow_p50={fe.pct(fk, 0.5):.1f} faults_per_krow_p90={fe.pct(fk, 0.9):.1f} prefill_passes={len(m)} "
             f"prefill_rows_p50={fe.pct(f.samples.get('rows', []), 0.5):.0f} pass_ms_p50={fe.pct(f.samples.get('pass_ms', []), 0.5):.0f} "
             f"decode_faults={int(c.get('decode_faults', 0))} decode_passes={int(c.get('decode_passes', 0))}")
    if not m:
        return "NO_DATA", "no prefill pass in the window (decode-only, a non-solo rank or FLLIPER_FORMHP_PFGAP=0)", extra
    p90 = fe.pct(m, 0.9)
    if p90 > 0:
        return "IMPL_GAP", f"a prefill pass takes p90 {p90:.0f} major faults (pages read from disk on the hot path: swap or file-backed)", extra
    return "OK", "no major fault in the prefill passes of the window", extra


def note_batch(batch: Any) -> None:
    """PFGAP ``emit`` (every iteration of the solo host): this iteration's batch -- None = idle, an extend = prefill with its rows,
    else decode. Booked when the NEXT iteration closes (the overlap shift, review 84 (3a))."""
    try:
        if batch is None:
            _S["cur"] = None
            return
        fm = getattr(batch, "forward_mode", None)
        if fm is not None and fm.is_extend():
            _S["cur"] = ("prefill", int(getattr(batch, "extend_num_tokens", 0) or 0))
        else:
            _S["cur"] = ("decode", 0)
    except Exception:  # noqa: BLE001
        _S["cur"] = None


def on_begin(now: float = None, flt: int = None) -> None:
    """PFGAP ``begin``: close the iteration that just ended -- its major faults go to the PREVIOUS pass (whose forward finished in it)."""
    try:
        f = _majflt() if flt is None else int(flt)
        t = time.perf_counter() if now is None else float(now)
        prev_f, prev_t, owner = _S["flt"], _S["t"], _S["prev"]
        _S["flt"], _S["t"] = f, t
        _S["prev"], _S["cur"] = _S["cur"], None   # the pass of the iteration that ended owns the next one
        if prev_f is None or owner is None:     # first iteration, or an idle pass: booked to nothing
            return
        d = max(0, f - prev_f)
        fe = _fe()
        if fe is None:
            return
        kind, rows = owner
        if kind == "prefill" and rows > 0:
            fe.observe(NAME, float(rows), key="rows")
            fe.observe(NAME, (t - prev_t) * 1000.0, key="pass_ms")
            fe.observe(NAME, d * 1000.0 / rows, key="faults_per_krow")
            fe.observe(NAME, float(d))
        else:
            fe.count(NAME, "decode_faults", d)
            fe.count(NAME, "decode_passes")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        pass
