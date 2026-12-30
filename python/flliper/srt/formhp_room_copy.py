# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROOM-RAM-COPY: the lendable host expert slots keep a permanent copy in host RAM (formhp-lendcopy2-1030).

Basalt's permanent host-RAM copy of the expert slots a prefill may lend, rebuilt for Form B.

WHAT BASALT DOES (jesdga95/basalt @ b9f9b125, MIT, Copyright Jesus Gulfo; read, not ported)
--------------------------------------------------------------------------------------------
``src/core/expert_source.cpp`` 912-918 / 1204: "The prompt path's lend region: its slots' experts are streamed from here during
a prompt and copied back into their slots after it, so the ones that fit next to the free places are kept here too (from the
last slot down: a short prompt lends only the last few)" -- the RAM complement holds every expert NOT in the GPU cache AND the
experts of the lend region; ``"%lld of the prompt path's %lld lendable slots keep their experts in RAM too"``. A lend is then
only "this slot is free now" (no device -> host copy), the give-back only a host -> device copy out of that RAM. The RAM side
is filled from the model FILE (mapped / pread), never from the card.

WHAT WAS MISSING HERE (cause A)
-------------------------------------------------------------------------------------------------
Form B's lend is the chunk room (``formhp_chunk_fit.ChunkFit.room`` -> ``HostKvElastic.set_transient`` -> ``_grow``): the
coldest host experts are DEMOTED to the CPU tier. A victim with a standby CPU copy is a tier FLIP; one without is converted on
the card and copied down (Marlin -> ggml, D2H, ~1.1-1.4 ms per victim on the scheduler thread). Since LAZY RESERVE
(formhp-kvdb-1026) no host expert has a copy at boot, copies appear only by the KV-AHEAD copy-down (card D2H beside the rounds,
PAUSED while a request decodes: formhp-standpause-1028) and are given back to the OS by the RESERVE release. Under agent load
the room's victims therefore had no copy (formb196 "939 of 2304 victim(s) have no CPU copy yet") -> 64-row chunks.

WHAT THIS DOES (Basalt's procedure on Form B's own parts)
-----------------------------------------------------------
* the LEND BAND: per layer the coldest host experts a chunk room of the lend ceiling would demote -- the ceiling is
  ``FLLIPER_FORMHP_ROOM_RAM_COPY_MIB`` or, 0 (default), the chunk room's own ceiling (``formhp_chunk_fit.room_ceiling_bytes``:
  FLLIPER_FORMHP_ROOM_LEND_PCT of the boot arena, FLLIPER_FORMHP_ROOM_KEEP_SLOTS kept per layer) at the KV stage of now;
* every band expert keeps a STANDBY copy in a CPU row (the CPU tier's own rows: the RESERVE rows of LAZY RESERVE or a free
  tier row -- page-locked by the store's FORMHP-RESERVE-PIN worker once written, the cold stream / hand-back DMA them);
* the copy is built from HOST STORAGE ONLY, on a background thread pinned off the CPU tier's hot cpus (formhp_bg_pin, the
  host has one NUMA node: the rows' pages are first touched there): the packed CPU-tier store (``formhp_cpu_store``, the
  record ``e x rec`` read by ``pread`` straight into the row, crc32-checked) first, the checkpoint (repacked on the CPU,
  ``expert_from_native_projections`` -- the boot's own CPU-tier path; written through into the store) second. NO CUDA call,
  no card stream, no D2H: it runs beside the decode (the standing pause was about the card's copy engine and the GIL-heavy
  converter, neither is touched here);
* KEPT CURRENT: the band is re-picked at every cascade commit (``ex.commits``), every change of ``k`` / the KV stage / the room,
  and every ``SCAN_S``; a band expert without a copy (a swap brought it in from a 3080, the cascade overwrote its row, a heat
  shift moved it into the band) is copied again. Weights never change, so a copy is valid for its EXPERT wherever the
  expert lives; the one danger is a ROW whose claim names an expert it no longer holds -- the row protocol below excludes it;
* the copies of the band (x ``BAND_MARGIN``) are never given back by the RESERVE release (``HostKvElastic._ahead_protected``).

THE ROW PROTOCOL (the same as the KV-AHEAD copy-down, formhp-rowclaim / seqscale2 / rowseq-1028)
------------------------------------------------------------------------------------------------
* scheduler thread: a job reserves FREE rows (no CPU expert references them, no host expert's standby, not the cascade's job
  destination, not KV-AHEAD's) and drops any stale claim on them FIRST; the reserved rows are no free row for anyone
  (``_standby_of``, ``prestage``, the cascade's ``cpu_rows_claimed``, the RESERVE release);
* worker: the row's write window opens (seqlock odd, ``HostSwapStore.row_writing``) before the first byte -- the page prefault
  of the row (a byte per 4 KiB) is a write too and runs INSIDE that window (formhp-rc2-1104);
* scheduler thread (adopt): the window closes with the scales (``_adopt_row`` -> ``HostSwapStore.write``: filled, pin, door,
  zero-copy notice), then the claim ``holder[layer][row] = expert`` -- only while the expert is a host expert without another
  standby copy (else the row is a complete, unclaimed row the release may take). A row the map references by then is named as
  an error and never touched; a row written but not finished keeps its window open (the fill refuses it, the next complete
  write closes it).
* every map / arena edit of the executor stops the job first (``HostKvElastic.ahead_stop``) -- one batch, then adopt.

RANK UNIFORMITY: Form B's host is a world of one after the detach; the copy is the host process's alone, it sends no control
record, changes no cell and adds no collective. The lend decision it makes cheaper is the host's only decision (the peers learn
the cells of the grow, as before).

Fremdprojekte: Basalt (MIT) -- the procedure (lend region kept in RAM, filled from the file, give-back = H2D); the packed
store read discipline is already Basalt's ``FileExpertSource`` pattern (formhp_cpu_store). Nothing new imported.

Switch: ``FLLIPER_FORMHP_ROOM_RAM_COPY`` (default ON, new features on); 0 = the old form (copy-down + convert).
Lines: ``FORMHP-ROOM-RAM-COPY copy ...`` (per job, rate-limited), ``... ready ...`` (band covered), ``... OFF ...``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import time
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _ef_cur():
    """formhp-expfmt-1030: the boot's routed-expert format (formhp_expert_format.current())."""
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current()

MARK = "FORMHP-ROOM-RAM-COPY"
#: experts one job copies at most (one job at a time; the next tick starts the next one)
JOB_MAX = 512
#: the band is re-picked at least this often (and at every cascade commit / k / stage / room change)
SCAN_S = 1.0
#: ... but never more often than this (a burst of cascade commits costs one scan: ~48 layers x ~50 us on the scheduler thread)
SCAN_MIN_S = 0.2
#: copies kept from the RESERVE release: the coldest band x this host experts per layer (a heat shift at the band's edge moves
#: no copy back and forth)
BAND_MARGIN = 1.10
#: NAMED START VALUE until measured: ms per expert of the RAM copy (store pread of one 2.64 MiB record + crc32)
RAM_MS_SEED = 1.0
#: at most one copy line per this many seconds (the jobs in between are summed into it)
LINE_EVERY_S = 10.0

#: formhp-rc2-1104: worker lanes for one job (rows are disjoint by reservation; Vorgabe 1 = the single-lane picture, Clamp 1..4)
LANES_ENV = "FLLIPER_FORMHP_ROOM_RAM_COPY_LANES"
LANES_DEFAULT = 2   # Plan v8 P-d, Vorgabe AN: two lanes; FEATURE-EFFECT room_copy_bw names lanes=2 against 1
LANES_MAX = 4
#: MiB of available memory at/below which the store's page-cache copies get DONTNEED'd (above: the cache stays -- re-reads of a
#: re-picked band hit it and a second scan does not pay the disk twice; host RAM warns, never refuses)
FLOOR_ENV = "FLLIPER_FORMHP_ROOM_RAM_COPY_KEEP_FLOOR_MIB"
FLOOR_DEFAULT_MIB = 8192.0
#: the available-memory read is an instrument: re-read at most this often (seconds), at most this many bytes per file
FLOOR_TTL_S = 2.0
_PROC_READ_MAX = 4096
_CG_ROOT = "/sys/fs/cgroup"


#: formhp-roomchg-1105 Hebel 5: the scheduler-thread time per tick that ``pump`` spends adopting the RUNNING job's finished experts
ADOPT_SLICE_ENV = "FLLIPER_FORMHP_ROOM_ADOPT_SLICE_MS"
ADOPT_SLICE_DEFAULT_MS = 5.0
#: formhp-roomchg-1105 Hebel 5: a KV grow plans around the running job (its unadopted reserved rows are no free row) instead of stopping it
KEEP_ON_GROW_ENV = "FLLIPER_FORMHP_ROOM_COPY_KEEP_ON_GROW"


def adopt_slice_ms() -> float:
    """formhp-roomchg-1105 Hebel 5 ((5)): ``pump`` adopts the running job's finished
    experts in slices of at most this many ms per tick (round boundary), so a grow finds them adopted instead of adopting a big job in
    ``ahead_stop("grow")`` (230ci: pre outliers 120 / 500 ms). 0 = adopt at the job's end only (the old form)."""
    try:
        return max(0.0, float(os.environ.get(ADOPT_SLICE_ENV, "") or ADOPT_SLICE_DEFAULT_MS))
    except ValueError:
        return ADOPT_SLICE_DEFAULT_MS


def side_pump_on() -> bool:
    """formhp-roundside-B2-1105 (default on): the room RAM copy's adoption (the store half: scales, window, fill mark, pin, door register)
    runs on the side thread (``formhp_side_elastic`` job ``rpump``); the round boundary only claims the rows. 0 = slices on the round path."""
    return _switch("FLLIPER_FORMHP_SIDE_RPUMP", True)


def side_scan_on() -> bool:
    """formhp-roundside-B4-1105 (default on): the band re-pick + the job's row plan (``_scan`` / ``_start``) run on the side thread from a
    boundary snapshot; the boundary checks the plan once more and starts the job. 0 = on the round path (every SCAN_S)."""
    return _switch("FLLIPER_FORMHP_SIDE_RSCAN", True)


def side_scan_active() -> bool:
    if not side_scan_on():
        return False
    try:
        from flliper.srt import formhp_side_elastic as _se

        return bool(_se.rscan_running())
    except Exception:  # noqa: BLE001
        return False


def _kick_rpump_if_backlog(job: Dict[str, Any]) -> None:
    """formhp-a2-review-1108 (review of formhp-a2-polls-1108): the release point of the job's lock. ``side_adopt`` takes the lock
    without waiting and returns None when it is taken -- in the event form nothing woke it again but the next finished row, and
    after the job's last row nothing at all (the tail then went to the round path at the job's end). Finished rows left
    unclaimed here kick the rpump job: one length compare, and at most flag + ``Event.set`` (``kick_rpump``: no-op in the old
    form, without the side job, or while a budget hold is armed)."""
    try:
        if max(int(job.get("adopted_i", 0)), int(job.get("side_claim", 0))) < len(job["done"]):
            from flliper.srt import formhp_side_elastic as _se

            _se.kick_rpump()
    except Exception:  # noqa: BLE001 -- a wake never breaks the adoption
        pass


def side_pump_active() -> bool:
    """The side job is installed and running (else the round path adopts in slices as before)."""
    if not side_pump_on():
        return False
    try:
        from flliper.srt import formhp_side_elastic as _se

        return bool(_se.rpump_running())
    except Exception:  # noqa: BLE001
        return False


def keep_on_grow_on() -> bool:
    """formhp-roomchg-1105 Hebel 5 (default on): a KV grow does not stop (join) the running room RAM copy -- the copy reads host
    storage and writes only its reserved CPU rows, no device byte; the grow adopts what is finished (``adopt_done``) and plans around
    the reserved rows not yet adopted (``busy_rows``: no free row, no standby). 0 = the grow stops and adopts the job as before."""
    return _switch(KEEP_ON_GROW_ENV, True)


def lanes_n() -> int:
    try:
        n = int(str(os.environ.get(LANES_ENV, "") or LANES_DEFAULT).strip())
    except ValueError:
        n = LANES_DEFAULT
    return max(1, min(LANES_MAX, n))


def _split_lanes(items: Sequence[Tuple[int, int, int]], n: int) -> List[List[Tuple[int, int, int]]]:
    """Round-robin over the coldest-first item list: every lane keeps the cold-to-warm order for its own rows, the lanes are
    disjoint because each item appears exactly once."""
    lanes: List[List[Tuple[int, int, int]]] = [[] for _ in range(max(1, int(n)))]
    for i, it in enumerate(items):
        lanes[i % len(lanes)].append(it)
    return lanes


def _lane_start(name: str, target: Any, args: Tuple[Any, ...]) -> Any:
    """nemochonk-1219 (e12): a helper lane of a copy job on the PERSISTENT worker of its name (``formhp_sched_thread``, the facility the
    job's coordinator runs on since formhp-h3-1105) -- it was a ``threading.Thread`` per job, so everything the lane keeps per thread
    died with every job: the checkpoint source's shard handles (``ThreadShardSource``: one ``safe_open`` per thread and shard; each
    open parses the shard's header, 1.9-2.5 MB of JSON on Mistral Large 5's expert shards, with the GIL held) were opened again by
    lane 1 in every job, the default being two lanes. Answers ``join()`` like the thread it replaces; a busy worker or the switch off
    (``FLLIPER_FORMHP_SCHED_PERSISTENT_THREADS=0``) = a fresh thread, as before."""
    try:
        from flliper.srt import formhp_sched_thread as _st

        return _st.start(name, target, args)
    except Exception:  # noqa: BLE001 -- the facility is unavailable: the thread of before
        th = threading.Thread(target=target, args=args, name=name, daemon=True)
        th.start()
        return th


def floor_mib() -> float:
    try:
        return float(str(os.environ.get(FLOOR_ENV, "") or FLOOR_DEFAULT_MIB).strip())
    except ValueError:
        return FLOOR_DEFAULT_MIB


def _read_head(path: str) -> str:
    """At most ``_PROC_READ_MAX`` bytes of a proc/cgroup file ('' when unreadable): the fields read below sit in the first lines,
    the rest of /proc/meminfo or memory.stat is never read."""
    try:
        with open(path, "r") as f:
            return f.read(_PROC_READ_MAX)
    except Exception:  # noqa: BLE001
        return ""


def _field(text: str, key: str) -> Optional[float]:
    for line in text.splitlines():
        if line.startswith(key):
            parts = line.split()
            try:
                return float(parts[1])
            except (IndexError, ValueError):
                return None
    return None


def _host_avail_mib() -> float:
    """MemAvailable from /proc/meminfo (MiB); -1.0 = unreadable. Inside a container this is the HOST's figure."""
    kb = _field(_read_head("/proc/meminfo"), "MemAvailable:")
    return -1.0 if kb is None else kb / 1024.0


def _cgroup_avail_mib(root: str = _CG_ROOT) -> float:
    """formhp-rc2-1104: the container's own headroom (memcg): limit - (usage - (page cache - shmem)), MiB; -1.0 = no limit / not readable.
    cgroup v2 ``memory.max`` / ``memory.current`` / ``memory.stat file``, cgroup v1 ``memory/memory.limit_in_bytes`` /
    ``usage_in_bytes`` / ``stat cache``. The page cache WITHOUT shmem counts as reclaimable (MemAvailable counts the cache; the memfd CPU tier is shmem and is not)."""
    try:
        raw = _read_head(os.path.join(root, "memory.max")).strip()
        if raw and raw != "max":
            lim = float(raw)
            cur = float(_read_head(os.path.join(root, "memory.current")).strip() or "nan")
            st = _read_head(os.path.join(root, "memory.stat"))
            # ``file`` includes shmem/tmpfs, and the memfd CPU tier (open_cold_share, tens of GiB) is shmem: NOT reclaimable
            cache = max(0.0, (_field(st, "file ") or 0.0) - (_field(st, "shmem ") or 0.0))
        else:
            raw = _read_head(os.path.join(root, "memory", "memory.limit_in_bytes")).strip()
            if not raw:
                return -1.0
            lim = float(raw)
            if lim >= 2.0 ** 60:  # v1 'unlimited' is a huge number
                return -1.0
            cur = float(_read_head(os.path.join(root, "memory", "memory.usage_in_bytes")).strip() or "nan")
            st = _read_head(os.path.join(root, "memory", "memory.stat"))
            cache = max(0.0, (_field(st, "cache ") or 0.0) - (_field(st, "shmem ") or 0.0))
        if cur != cur:  # NaN: usage unreadable
            return -1.0
        return max(0.0, (lim - cur + cache)) / 2**20
    except Exception:  # noqa: BLE001
        return -1.0


def _mem_avail_mib() -> float:
    """Available memory (MiB) for the keep-or-evict decision: the smaller of the host's MemAvailable and the memcg's headroom;
    -1.0 = unreadable (treated as: no pressure -- host RAM never refuses)."""
    vals = [v for v in (_host_avail_mib(), _cgroup_avail_mib()) if v >= 0.0]
    return min(vals) if vals else -1.0


_KEEP: Dict[str, Any] = {"t": -1e18, "v": True}


def reset_keep_cache() -> None:
    _KEEP["t"], _KEEP["v"] = -1e18, True


def cache_keep(now: Optional[float] = None) -> bool:
    """True while the host has room for the store's page cache (no measurable pressure): then the read path does NOT evict
    its records. Unreadable state counts as no pressure (never a refusal). The answer is cached ``FLOOR_TTL_S`` seconds (the
    worker asks once per record, a record takes ~6 ms)."""
    t = time.monotonic() if now is None else float(now)
    if t - float(_KEEP["t"]) < FLOOR_TTL_S:
        return bool(_KEEP["v"])
    avail = _mem_avail_mib()
    v = avail < 0.0 or avail >= floor_mib()
    _KEEP["t"], _KEEP["v"] = t, v
    return v


_OFF = ("0", "false", "off", "no")


def _switch(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get(name, "") or "").strip().lower()
        return default if not raw else raw not in _OFF


def room_ram_copy_on() -> bool:
    """``FLLIPER_FORMHP_ROOM_RAM_COPY`` (default ON): the lend band keeps a permanent host-RAM copy (this module). 0 = the old
    form: copies only by the KV-AHEAD copy-down, victims without one converted on the card (Notaus)."""
    return _switch("FLLIPER_FORMHP_ROOM_RAM_COPY", True)


def band_mib_env() -> float:
    """``FLLIPER_FORMHP_ROOM_RAM_COPY_MIB`` (default 0 = the chunk room's own lend ceiling): the room bytes whose victims keep a
    copy."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_ROOM_RAM_COPY_MIB.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0.0, float(os.environ.get("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", "0") or 0.0))
        except ValueError:
            return 0.0


# ---------------------------------------------------------------------------------------------------------------------
# the measured rate (ms per copied expert) -- the chunk fit's copy-wait price reads it
# ---------------------------------------------------------------------------------------------------------------------
_RATE: Dict[str, Any] = {"ewma": None, "n": 0}
_RATE_EMA = 0.3


def note_rate(n: int, ms: float) -> None:
    """A finished job: ``n`` experts copied in ``ms`` (worker wall time)."""
    if int(n) <= 0 or float(ms) <= 0.0:
        return
    per = float(ms) / int(n)
    _RATE["ewma"] = per if _RATE["ewma"] is None else (1.0 - _RATE_EMA) * float(_RATE["ewma"]) + _RATE_EMA * per
    _RATE["n"] += int(n)


def ms_per_expert() -> Tuple[float, str]:
    """(ms per expert, "measured" | "seed")."""
    if _RATE["ewma"] is None:
        return RAM_MS_SEED, "seed"
    return float(_RATE["ewma"]), "measured"


def bw_note(gbps: float, crc_bad: int, lanes: int) -> None:
    """FEATURE-EFFECT ``room_copy_bw`` (formhp-rc2-1104): the copy line's gbps feeds a higher-is-better series, Soll >= 10.
    HARM ONLY when ``crc_bad`` > 0 (the byte identity of the store read is the whole point of the path); a missed Soll is
    NO_EFFECT, never HARM. ``crc_bad`` is the DELTA since the last note. door_wait / cpu_rtt are not metered twice here: they
    keep their own lines (door= in FORMHP-DSTEP, the detach cpu_rtt); the NO_EFFECT line cross-names them."""
    try:
        from flliper.srt import feature_effect as fe

        if "room_copy_bw" not in fe._FEATURES:
            fe.register("room_copy_bw", "gbps_p50", 10.0, 5.0, cost="one observe per copy line", lower_is_better=False,
                        physics_src="~4-7 GB/s single-core page-cache memcpy + hw crc32; >=10 needs the lane spread",
                        verdict_fn=_bw_verdict)
        fe.observe("room_copy_bw", float(gbps))
        if crc_bad:
            fe.count("room_copy_bw", "crc_bad", int(crc_bad))
        fe.observe("room_copy_bw", float(lanes), key="lanes_last")   # the lane count LIVE (last observation)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _bw_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    c = f.counters
    gs = f.samples.get("metric", [])
    ls = f.samples.get("lanes_last", [])
    crc = int(c.get("crc_bad", 0))
    extra = "gbps_p50=%.2f lanes=%d crc_bad=%d (door_wait/cpu_rtt: their own lines: door= in FORMHP-DSTEP, cpu_rtt in the detach line)" % (
        fe.pct(gs, 0.5), int(ls[-1]) if ls else 0, crc)
    if crc:
        return "HARM", "%d store records failed their crc in the window (%.0f s) -- byte identity is the point" % (crc, win_s), extra
    if gs and fe.pct(gs, 0.5) < 10.0:
        return "NO_EFFECT", "gbps p50 %.2f under the Soll 10 (%.0f s) -- no harm; raise LANES_ENV or check door_wait/cpu_rtt for the side that climbed" % (
            fe.pct(gs, 0.5), win_s), extra
    return "OK", "no window below the Soll yet (%d samples, p50 %.2f)" % (len(gs), fe.pct(gs, 0.5) if gs else -1.0), extra


def reset_rate() -> None:
    _RATE["ewma"], _RATE["n"] = None, 0


# ---------------------------------------------------------------------------------------------------------------------
# the source: one expert's CPU-tier bytes from host storage into a CPU row
# ---------------------------------------------------------------------------------------------------------------------
def _row_mv(t: Any) -> memoryview:
    """Writable flat byte view of a CPU row tensor (uint8, contiguous, on the CPU)."""
    if not t.is_contiguous():
        raise ValueError("CPU row tensor is not contiguous")
    return memoryview(t.numpy()).cast("B")


_ZEROS = bytes(1 << 16)


def _readahead_on() -> bool:
    raw = str(os.environ.get("FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD", "") or "").strip().lower()
    return not raw or raw not in ("0", "false", "off", "no")


def _crc_zeros(n: int, c: int) -> int:
    while n > 0:
        m = min(n, len(_ZEROS))
        c = zlib.crc32(memoryview(_ZEROS)[:m], c)
        n -= m
    return c


def _pread_into(fd: int, mv: memoryview, off: int) -> int:
    done = 0
    n = len(mv)
    while done < n:
        got = os.preadv(fd, [mv[done:]], off + done)
        if got <= 0:
            break
        done += got
    return done


def _pread_record(fd: int, gu: memoryview, dn: memoryview, off: int, down_off: int, rec: int) -> bool:
    """ONE scatter ``preadv`` per record: gu, the pad to ``down_off``, dn, the pad to the record end -- four vectors, one
    syscall, a longer sequential run for the read-ahead (before: two seeks inside every record). The pad bytes land in
    throw-away scratch; the crc folds the same zeros as the two-read form did -- byte-for-byte identical rows and crc.
    Returns True ONLY when all ``rec`` bytes were read (a short read / EOF / error is False)."""
    pad1, pad2 = int(down_off) - len(gu), int(rec) - int(down_off) - len(dn)
    if pad1 < 0 or pad2 < 0 or not hasattr(os, "preadv"):
        return _pread_into(fd, gu, off) == len(gu) and _pread_into(fd, dn, off + int(down_off)) == len(dn)
    # parts of length 0 are LEFT OUT: ``os.preadv`` needs writable buffers and ``memoryview(b"")`` is not one (BufferError, which is no
    # OSError -- it would switch ROOM-RAM-COPY off for the boot). The production NVFP4 row has BOTH pads 0 (gu 450 x 4096, down 225 x
    # 4096 bytes; ``StoreGeom`` aligns to 4096).
    scratch = bytearray(max(pad1, pad2))
    parts = [mv for mv in (gu, memoryview(scratch)[:pad1], dn, memoryview(scratch)[:pad2]) if len(mv)]
    total = int(rec)
    done = 0
    while done < total:
        vecs, acc = [], 0
        for mv in parts:
            b = acc + len(mv)
            if b > done:
                vecs.append(mv[done - acc:] if done > acc else mv)
            acc = b
        if not vecs:
            break
        try:
            got = os.preadv(fd, vecs, off + done)
        except OSError:
            return False
        if got <= 0:
            break
        done += got
    return done == total


def _prefault_row(row: Any) -> None:
    """First-touch the destination pages (one byte per 4 KiB) of a fresh row so its page faults are taken in one tight loop
    instead of inside the record read. WRITES BYTES: call it ONLY inside the row's write window (seqlock odd,
    ``HostSwapStore.row_writing``) -- outside a reader could see an even sequence over half-zeroed bytes."""
    for t in (getattr(row, "gu", None), getattr(row, "down", None)):
        if t is None:
            continue
        try:
            a = t.numpy().reshape(-1)
            step = max(1, 4096 // max(1, int(a.dtype.itemsize)))
            a[::step] = 0
        except Exception:  # noqa: BLE001 -- a fake row in a test: the faults ride along with the copy as before
            pass


#: what a job's end leaves to put away is said in the log from so many ms on (or when somebody waited for the end)
AWAY_SAID_MS = 20.0


class RowSource:
    """``fill(row, layer, expert) -> (sg, su, sd)``: the expert's ggml NVFP4 bytes (the CPU tier's own form) written into
    ``row.gu`` / ``row.down`` out of host storage -- the packed CPU-tier store first (``pread`` of the record's gu and down
    parts straight into the row, crc32 over the record checked), the checkpoint second (repacked on the CPU exactly as the
    boot builds its CPU tier, then written through into the store). No CUDA call. One worker thread uses it at a time."""

    def __init__(self, store: Any = None, ckpt: Any = None, *, write_through: bool = True):
        self.store = store
        self.ckpt = ckpt
        self.write_through = bool(write_through) and store is not None
        self._idx: Dict[int, np.ndarray] = {}
        self._fds: Dict[int, int] = {}
        self._wfds: Dict[int, int] = {}
        self._dirty: Set[int] = set()
        self._ckpt_layers: Set[int] = set()
        # formhp-rc2-1104: the lanes of one job share this source -- the stats counters and the fd / index caches are guarded
        self._lock = threading.Lock()
        self._wlock = threading.Lock()   # the write-through side: geometry booking + the write-fd cache
        self._away = threading.Lock()    # ``flush``: one at a time (the next job may be through before the last one's files are put away)
        self.stats = {"store": 0, "ckpt": 0, "crc_bad": 0, "written": 0, "write_skip": "", "geom_bad": 0}

    def _bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] = int(self.stats.get(key, 0)) + int(n)

    # -- the store ------------------------------------------------------------------------------------------------------
    def _index(self, l: int) -> np.ndarray:
        with self._lock:
            ix = self._idx.get(l)
            if ix is None:
                ix = self._idx[l] = self.store.index(l)
            return ix

    def _fd(self, l: int) -> int:
        with self._lock:
            fd = self._fds.get(l)
            if fd is None:
                fd = self._fds[l] = os.open(self.store.bin_path(l), os.O_RDONLY)
            return fd

    def _store_geom(self, l: int) -> Any:
        """formhp-generic-1031: the store's row geometry of layer ``l`` -- per layer when the store keeps per-layer geometries
        (GGUF: the row bytes follow the layer's ggml types), else the one geometry of every layer."""
        st = self.store
        if st is None:
            return None
        gs = getattr(st, "geoms", None)
        if gs is not None:
            return gs.get(int(l))
        return getattr(st, "geom", None)

    def prefetch(self, items: Sequence[Tuple[int, int, int]]) -> int:
        """formhp-pfree-1104 READAHEAD: ask the kernel for every store record of a job at once (``posix_fadvise(WILLNEED)``, advisory, no data
        read on this thread) before the worker reads them one by one. 230bj ROOM-RAM-COPY: 0.41-0.58 GB/s = 6.7-7.7 ms per 2.64-MiB expert, of
        which crc32 is ~0.5 ms (measured on this host) -- the rest is the serial ``preadv`` at queue depth 1 out of a ~64-GiB store that does not
        stay in the page cache, on a nice'd background thread. Returns how many records were advised. ``FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD``
        (default ON; 0 = no advice). Never raises."""
        if self.store is None or not _readahead_on() or not hasattr(os, "posix_fadvise"):
            return 0
        n = 0
        for l, e, _r in items:
            try:
                g = self._store_geom(int(l))
                if g is None:
                    continue
                ix = self._index(int(l))
                if not (0 <= int(e) < ix.shape[0]) or not ix[int(e), 0] > 0:
                    continue
                os.posix_fadvise(self._fd(int(l)), int(e) * int(g.rec), int(g.rec), os.POSIX_FADV_WILLNEED)
                n += 1
            except Exception:  # noqa: BLE001 -- advice only
                continue
        self._bump("readahead", n)
        return n

    def _from_store(self, row: Any, l: int, e: int) -> Optional[Tuple[float, float, float]]:
        g = self._store_geom(l)
        if g is None:
            return None
        gu, dn = _row_mv(row.gu), _row_mv(row.down)
        if len(gu) != g.gu_bytes or len(dn) != g.down_bytes:
            self._bump("geom_bad")
            return None
        ix = self._index(l)
        if not (0 <= int(e) < ix.shape[0]) or not ix[e, 0] > 0:
            return None
        try:
            fd = self._fd(l)
        except OSError:
            return None
        off = int(e) * int(g.rec)
        if not _pread_record(fd, gu, dn, off, int(g.down_off), int(g.rec)):
            self._bump("crc_bad")
            return None
        # the store's crc32 runs over the whole record: gu, zero pad to down_off, down, zero pad to rec
        c = zlib.crc32(gu)
        c = _crc_zeros(int(g.down_off) - int(g.gu_bytes), c)
        c = zlib.crc32(dn, c)
        c = _crc_zeros(int(g.rec) - int(g.down_off) - int(g.down_bytes), c) & 0xFFFFFFFF
        if c != int(ix[e, 4]):
            self._bump("crc_bad")
            return None
        if hasattr(os, "posix_fadvise") and not cache_keep():
            # formhp-rc2-1104: the page-cache copy of this record goes ONLY under measurable memory pressure (floor env; host
            # and memcg). Above the floor the cache stays warm: the band's re-picks hit it, the second scan does not read the
            # disk twice. Nothing is ever refused for host RAM.
            try:
                os.posix_fadvise(fd, off, int(g.rec), os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        self._bump("store")
        return float(ix[e, 1]), float(ix[e, 2]), float(ix[e, 3])

    def _write_store(self, l: int, e: int, g: Any) -> None:
        st = self.store
        with self._wlock:  # formhp-rc2-1104: two lanes must not book a layer's geometry twice
            geom = self._store_geom(l)
            if geom is None:
                from flliper.srt.layers.moe.formhp_cpu_store import StoreGeom

                geom = StoreGeom.of(g)
                # formhp-generic-1031: a format with per-layer rows (ops.cpu_row_geometry, GGUF) books the geometry of THIS layer
                # (one geometry for every layer wrote a 1740800 B row into a 1408000 B record of another layer: formb219)
                if getattr(st, "geoms", None) is not None or getattr(_ef_cur().ops, "cpu_row_geometry", None) is not None:
                    st.set_geoms({int(l): geom})
                else:
                    st.set_geom(geom)
        if self.stats["write_skip"]:
            return
        why = st.write_room(int(geom.rec))
        if why is not None:
            self.stats["write_skip"] = why
            return
        # formhp-int4gil-1031: the record's bytes written from the row's own buffers (no 2.6 MiB bytearray, no two numpy copies of
        # it); the file content and the crc are the old ones (gu, zero pad to down_off, down, zero pad to rec)
        gu_mv = memoryview(g.gu.contiguous().reshape(-1).numpy()).cast("B")
        dn_mv = memoryview(g.down.contiguous().reshape(-1).numpy()).cast("B")
        if len(gu_mv) != int(geom.gu_bytes) or len(dn_mv) != int(geom.down_bytes):
            raise ValueError(f"{MARK}: row bytes {len(gu_mv)}/{len(dn_mv)} != the store record {geom.gu_bytes}/{geom.down_bytes}")
        pad1 = int(geom.down_off) - int(geom.gu_bytes)
        pad2 = int(geom.rec) - int(geom.down_off) - int(geom.down_bytes)
        c = _crc_zeros(pad2, zlib.crc32(dn_mv, _crc_zeros(pad1, zlib.crc32(gu_mv)))) & 0xFFFFFFFF
        with self._wlock:
            fd = self._wfds.get(l)
            if fd is None:
                fd = self._wfds[l] = os.open(st.bin_path(l), os.O_WRONLY | os.O_CREAT, 0o644)
        base = int(e) * int(geom.rec)
        for mv, off in ((gu_mv, 0), (bytes(pad1), int(geom.gu_bytes)), (dn_mv, int(geom.down_off)),
                        (bytes(pad2), int(geom.down_off) + int(geom.down_bytes))):
            mv = memoryview(mv)
            done = 0
            while done < len(mv):
                done += os.pwrite(fd, mv[done:], base + off + done)
        ix = self._index(l)
        ix[e] = (1.0, float(g.sg), float(g.su), float(g.sd), float(c))
        with self._lock:
            self._dirty.add(int(l))
        self._bump("written")

    # -- the checkpoint ---------------------------------------------------------------------------------------------------
    def _from_ckpt(self, row: Any, l: int, e: int) -> Tuple[float, float, float]:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        ne = self.ckpt.native_expert(int(l), int(e))
        with self._lock:
            self._ckpt_layers.add(int(l))
        g = _ef_cur().ggml_from_native(ne.gate, ne.up, ne.down)  # formhp-expfmt-1030: the boot's expert format
        if tuple(g.gu.shape) != tuple(row.gu.shape) or tuple(g.down.shape) != tuple(row.down.shape):
            raise ValueError(f"{MARK}: expert ({l}, {e}) geometry {tuple(g.gu.shape)}/{tuple(g.down.shape)} does not fit the "
                             f"CPU row {tuple(row.gu.shape)}/{tuple(row.down.shape)}")
        row.gu.copy_(g.gu)
        row.down.copy_(g.down)
        self._bump("ckpt")
        if self.write_through:
            try:
                self._write_store(l, e, g)
            except Exception as exc:  # noqa: BLE001 -- the store is an accelerator: named once, the copy stands
                self.stats["write_skip"] = f"{type(exc).__name__}: {exc}"[:160]
        return float(g.sg), float(g.su), float(g.sd)

    def peek_scales(self, l: int, e: int) -> Optional[Tuple[float, float, float]]:
        """formhp-nanscale-1102: the packed store's scales of expert ``e`` of layer ``l`` (index entry only, no read of the record), or
        None when the store holds none. A fresh read for the quarantine's release."""
        if self.store is None:
            return None
        try:
            ix = self._index(int(l))
            if not (0 <= int(e) < ix.shape[0]) or not ix[e, 0] > 0:
                return None
            return float(ix[e, 1]), float(ix[e, 2]), float(ix[e, 3])
        except Exception:  # noqa: BLE001
            return None

    def fill(self, row: Any, l: int, e: int) -> Tuple[float, float, float]:
        got = self._from_store(row, l, e) if self.store is not None else None
        if got is not None:
            return got
        if self.ckpt is None:
            raise LookupError(f"{MARK}: expert ({l}, {e}) is not in the CPU-tier store and no checkpoint source is wired")
        return self._from_ckpt(row, l, e)

    def reference(self, row: Any, l: int, e: int) -> Optional[Tuple[float, float, float]]:
        """What the audit holds a live expert against (layers/moe/formhp_live_audit): the store's record or, of a source without a store, the checkpoint's expert in the same form. None = the store has none."""
        return self._from_store(row, l, e) if self.store is not None else self._from_ckpt(row, l, e)

    def flush(self) -> str:
        """Puts away what the copies have used: the written layers' store indexes go to disk (atomic replace; the record bytes were written before), and the checkpoint's shards leave the page cache -- under measurable memory pressure
        only, like the store's records (``cache_keep``): the next job reads the same shards. Runs behind the job's end, beside the next job perhaps: each takes the layers noted so far, what is noted meanwhile is the next one's.
        -> what was done, for the log."""
        with self._away:
            keep = cache_keep()
            with self._lock:
                dirty, self._dirty = self._dirty, set()
                read = self._ckpt_layers
                if not keep:
                    self._ckpt_layers = set()
            for l in () if keep else sorted(read):
                try:
                    self.ckpt.layer_done(l)
                except Exception:  # noqa: BLE001 -- page cache only
                    pass
            for l in sorted(dirty):
                try:
                    os.fdatasync(self._wfds[l])
                except (KeyError, OSError):
                    pass
                try:
                    self.store.write_index(l, self._idx[l])
                except Exception as exc:  # noqa: BLE001 -- an unwritten index only means the next boot repacks
                    self.stats["write_skip"] = f"index: {type(exc).__name__}: {exc}"[:160]
            return f"checkpoint: {len(read)} layer(s) {'stay in' if keep else 'left'} the page cache; store: {len(dirty)} index(es) written"

    def close(self) -> None:
        self.flush()
        for d in (self._fds, self._wfds):
            for fd in d.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            d.clear()


# ---------------------------------------------------------------------------------------------------------------------
# the band and its copies
# ---------------------------------------------------------------------------------------------------------------------
class RoomRamCopy:
    """The lend band's permanent copies for one :class:`formhp_kv_elastic.HostKvElastic` (``ex.room_copy``). Every method but
    :meth:`_run` runs on the scheduler thread."""

    def __init__(self, ex: Any, source: Any, *, background: bool = True, band_bytes: Optional[int] = None):
        self.ex = ex
        self.source = source
        self.background = bool(background)
        self.band_bytes_fixed = None if band_bytes is None else max(0, int(band_bytes))
        self.job: Optional[Dict[str, Any]] = None
        self.reserved: Dict[int, Set[int]] = {}
        self.band: Dict[int, List[int]] = {}
        self.band_set: Dict[int, Set[int]] = {}
        self.keep_set: Dict[int, Set[int]] = {}
        self.k_lend: Optional[int] = None
        self.band_n = 0
        self.covered = 0
        self.broken = ""
        self._sig: Optional[Tuple[int, ...]] = None
        self._next_scan = -1e18
        self._last_scan = -1e18
        self._line_t = -1e18
        self._acc = {"rows": 0, "store": 0, "ckpt": 0, "ms": 0.0, "bytes": 0, "jobs": 0}
        self._crc_noted = 0   # RowSource crc_bad already handed to FEATURE-EFFECT room_copy_bw (it takes the delta)
        self._ready_said = False
        #: formhp-rcsnap-1102: guards the dict swaps below (reserved / band / keep) against the walks that read them from
        #: the cascade / release threads (claimed(), protected()) -- snapshot-under-lock instead of live iteration
        self._lock = threading.Lock()
        #: formhp-rcstop2-1102: a land / fill_free edit was refused for this copy and waits for it -- no new job starts meanwhile
        #: (else a job started right after the stop would refuse the retry again, every tick)
        self.edit_pending = False
        self.counters = {"jobs": 0, "rows": 0, "stale": 0, "spare": 0, "short": 0, "claim_dropped": 0, "home_hit": 0,
                         "unfinished": 0, "stopped": 0, "scans": 0, "ahead_skipped": 0}

    # -- state -----------------------------------------------------------------------------------------------------------
    def alive(self) -> bool:
        return not self.broken and room_ram_copy_on()

    def target_bytes(self) -> int:
        if self.band_bytes_fixed is not None:
            return int(self.band_bytes_fixed)
        mib = band_mib_env()
        if mib > 0:
            return int(mib * 2**20)
        try:
            from flliper.srt.formhp_chunk_fit import room_ceiling_bytes

            return int(room_ceiling_bytes(self.ex))
        except Exception:  # noqa: BLE001 -- no ceiling: no band (named by the ready line's band=0)
            return 0

    def covers(self, l: int, e: int) -> bool:
        """``e`` of layer ``l`` is a band expert: its copy comes from host RAM (the KV-AHEAD copy-down leaves it alone)."""
        if not self.alive():
            return False
        s = self.band_set.get(int(l))
        return bool(s) and int(e) in s

    def busy_rows(self) -> Dict[int, Set[int]]:
        """formhp-roomchg-1105 Hebel 5: {layer: reserved rows of the running job that are not adopted yet} -- their bytes are being
        written (or are written but not closed with their scales): a plan that keeps the job running counts them neither free nor
        standby. {} without a job."""
        job = self.job
        if job is None:
            return {}
        with self._lock:
            res = {int(l): set(v) for l, v in self.reserved.items()}
        for l, rs in (job.get("adopted_rows") or {}).items():
            if l in res:
                res[l] -= rs
        return {l: v for l, v in res.items() if v}

    def claimed(self) -> Dict[int, Set[int]]:
        """{layer: rows} the running job writes (no free row for anyone). formhp-rcsnap-1102: a COPY taken under the lock --
        the release / standby walks iterate it while the pump swaps ``reserved`` (boot 1101_214405 TP0 and the 1102 boots
        died in exactly that shape: reader inside the dict, writer between the swap and the holder pops)."""
        with self._lock:
            return {int(l): set(v) for l, v in self.reserved.items()}

    def coverage(self) -> Optional[float]:
        """Share of the band with a copy at the last scan (None = no band / off)."""
        if not self.alive() or self.band_n <= 0:
            return None
        return self.covered / float(self.band_n)

    def uncovered_victims(self, nbytes: int) -> Optional[float]:
        """formhp-lendcopy2-1030 lend price: the victims a room of ``nbytes`` would have to convert on the card -- its victim
        count x the band's uncovered share (the copies are built coldest first, the room takes the coldest). None = no band
        (the chunk fit then prices the lend as before: measured, conversions included)."""
        cov = self.coverage()
        if cov is None or int(nbytes) <= 0:
            return None
        ex = self.ex
        try:
            sb = int(ex.arena.slots_boot)
            per = float(ex.arena.mapped(sb)) / max(1, sb * int(ex.L))  # bytes of one expert slot of one layer
        except Exception:  # noqa: BLE001
            return None
        if per <= 0:
            return None
        return (float(nbytes) / per) * max(0.0, 1.0 - cov)

    def protected(self) -> Set[Tuple[int, int]]:
        """(layer, row) the RESERVE release must keep: the copies of the band (x BAND_MARGIN) and every row the job writes."""
        out: Set[Tuple[int, int]] = set()
        for l, rows in self.claimed().items():
            out.update((int(l), int(r)) for r in rows)
        if not self.alive():
            return out
        ex = self.ex
        with self._lock:
            keep = {int(l): set(v) for l, v in self.keep_set.items()}
        for l, vs in keep.items():
            h = ex.holder.get(l) or {}
            for r, e in list(h.items()):
                if e in vs:
                    out.add((int(l), int(r)))
        return out

    # -- the band ----------------------------------------------------------------------------------------------------------
    def _k_lend(self) -> Optional[int]:
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        b = self.target_bytes()
        if b <= 0:
            return None
        need = ex.kv.need(int(ex.tokens), int(ex.boot_tokens)) if getattr(ex, "kv", None) is not None else 0
        gdn = getattr(ex, "gdn", None)
        if gdn is not None:
            need += gdn.need(int(gdn.tokens))
        k = KE.slots_for_stage(int(need) + int(b), ex.arena.freed, int(ex.arena.slots_boot))
        if k is None:
            k = int(getattr(KE, "MIN_HOST_SLOTS", 0))  # a ceiling beyond what the slots free: every lendable slot
        return int(k)

    def _scan(self) -> List[Tuple[int, int]]:
        """Re-pick the band (coldest first per layer) and return its experts without a copy, coldest first."""
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        self.counters["scans"] += 1
        k = self._k_lend()
        self.k_lend = k
        band: Dict[int, List[int]] = {}
        keep: Dict[int, Set[int]] = {}
        todo: List[Tuple[int, int, int]] = []  # (rank, layer, expert): coldest first across layers
        if k is None or k >= int(ex.k):
            bs: Dict[int, Set[int]] = {}
            with self._lock:
                self.band, self.band_set, self.keep_set, bs = {}, bs, bs, bs
                self.band_n = self.covered = 0
            return []
        heat = ex.heat()
        quar = self._release_quarantine()
        ahead = getattr(ex, "_ahead_job", None)
        in_ahead = {(int(it[0]), int(it[1])) for it in (ahead["items"] if ahead is not None else ())}
        n_all = cov = 0
        for l in range(int(ex.L)):
            tier_row, _slot_row, cpu_row_row = ex._rows(l)
            host = np.nonzero(np.asarray(tier_row) == KE.TIER_HOST)[0]
            n = int(host.size) - int(ex.arena.rows_of(l, int(k)))
            if n <= 0:
                continue
            h = np.asarray(heat[l], dtype=np.float64)[host]
            order = host[np.lexsort((host, h))].tolist()
            b = [int(e) for e in order[:n]]
            band[l] = b
            keep[l] = set(int(e) for e in order[:min(len(order), int(math.ceil(BAND_MARGIN * n)))])
            KE.row_holders(tier_row, cpu_row_row, ex.holder[l])
            _ref, standby, _free = ex._standby_of(l, tier_row, cpu_row_row, need_free=False)
            n_all += len(b)
            for i, e in enumerate(b):
                if e in standby:
                    cov += 1
                elif (l, e) in quar:
                    continue  # formhp-nanscale-1102: refused for non-finite scales -- no job plans it until a fresh read is finite
                elif (l, e) not in in_ahead:
                    todo.append((i, l, e))
        bs = {l: set(v) for l, v in band.items()}
        with self._lock:  # formhp-rcsnap-1102: readers take snapshots; the swap itself is atomic under the lock
            self.band, self.band_set, self.keep_set = band, bs, keep
            self.band_n, self.covered = n_all, cov
        todo.sort()
        return [(l, e) for _i, l, e in todo]

    def _release_quarantine(self) -> Dict[Tuple[int, int], str]:
        """formhp-nanscale-1102 (review 61 (4)): an expert leaves the quarantine when a FRESH read of its source (the store index
        entry) yields finite scales -- the only way it was ever refused here. Returns the experts still quarantined."""
        q = getattr(self.ex, "quarantine", None)
        if not q:
            return {}
        peek = getattr(self.source, "peek_scales", None)
        for key in list(q):
            sc = peek(int(key[0]), int(key[1])) if callable(peek) else None
            if sc is not None and all(math.isfinite(float(x)) for x in sc):
                q.pop(key, None)
                logger.info("%s expert (%d, %d) released from the quarantine: its store entry reads finite scales now", MARK,
                            int(key[0]), int(key[1]))
        return dict(q)

    # -- the pump (scheduler thread, once per tick) -------------------------------------------------------------------------
    def _signature(self) -> Tuple[int, ...]:
        ex = self.ex
        try:
            commits = int(ex.commits())
        except Exception:  # noqa: BLE001
            commits = -1
        gdn = getattr(ex, "gdn", None)
        return (commits, int(ex.k), int(ex.tokens), int(getattr(ex, "transient", 0) or 0),
                int(getattr(gdn, "tokens", 0) or 0))

    def pump(self, now: Optional[float] = None) -> Optional[str]:
        """Adopt a finished job; re-pick the band when it may have changed (a cascade commit, k / stage / room, SCAN_S) and start
        a job for its experts without a copy. Returns what it did."""
        if not self.alive():
            if self.job is not None:
                self.stop()
            return None
        job = self.job
        if job is not None:
            if not job["finished"].is_set():
                sl = adopt_slice_ms()
                if sl > 0 and job["error"] is None and not side_pump_active():
                    self._adopt_items(job, sl)  # formhp-roomchg-1105 Hebel 5: finished experts adopted at the round edge, in slices
                return "running"
            lk = job.get("side_lock")
            if lk is not None and lk.locked():
                return "running"  # formhp-roundside-B2-1105: the side job is inside a batch -- the job's end at the next boundary, no wait
            self._adopt()
        if self.edit_pending:
            return "edit pending"  # formhp-rcstop2-1102: the refused edit goes first; the scan state is untouched, the next tick asks again
        ex = self.ex
        if self._host_tight_hold(ex):
            return "host tight"
        t = float(ex.clock()) if now is None else float(now)
        sig = self._signature()
        if t < self._next_scan and sig == self._sig:
            return None
        if t - self._last_scan < SCAN_MIN_S:
            return None  # a change right after a scan: re-picked at the next tick past SCAN_MIN_S (the signature still differs)
        self._next_scan = t + SCAN_S
        self._last_scan = t
        self._sig = sig
        if side_scan_active():
            # formhp-roundside-B4-1105: the band re-pick + the job's row plan on the side thread (``scan_compute`` on a boundary snapshot);
            # the next boundary checks and starts it (``scan_apply``)
            snap = self.scan_snapshot(sig)
            if snap is not None:
                from flliper.srt import formhp_side_elastic as _se

                _se.offer_scan(self, snap)
                return "scan offered"
        todo = self._scan()
        if not todo:
            if self.band_n and not self._ready_said:
                self._ready_said = True
                self._ready_line()
            return "ready"
        self._ready_said = False
        return self._start(todo[:JOB_MAX])

    def _host_tight_hold(self, ex: Any) -> bool:
        """formhp-hostkonto-reserve-1130 (426): no NEW band copy while the host is near its account's floor (``HostKvElastic._host_tight``,
        read at the last release scan). Device Z1E54 = (425), 30.11.: "HOST-GIVE over ... 1337 row(s) = 3525 MiB given" (the host
        had been below its floor for 40 s) "FORMHP-ROOM-RAM-COPY copy rows=1006 ... mib=2652.5 ... src_store=16543"
        "ready band=4590 covered=4590 ... pinned_reserve_gib=12.70" -- this pump wrote every released copy again from the store (2.6 GiB read
        and pinned in two minutes), the give was undone and would have repeated. The copies that stand stay; the band fills again when the
        host has room (floor + step + FLLIPER_FORMHP_KV_RESERVE_STANDING_HEADROOM_MIB). A running job is finished and adopted as before."""
        tight = bool(getattr(ex, "_host_tight", False))
        said = bool(self.__dict__.get("_tight_said", False))
        if tight:
            self.counters["host_tight"] = self.counters.get("host_tight", 0) + 1
            if not said:
                self._tight_said = True
                logger.info("%s HOLD host tight: the host is near its account's floor -- no new band copy is written into pinned host RAM "
                            "(band=%d covered=%d; a lend converts an expert without a copy on the card, as before the copy existed)", MARK,
                            int(self.band_n), int(self.covered))
            return True
        if said:
            self._tight_said = False
            self._next_scan = -1e18                      # the band is re-picked at this tick
            logger.info("%s the host has room again: the band is filled again (%d tick(s) held)", MARK, int(self.counters.get("host_tight", 0)))
        return False

    def _start(self, todo: Sequence[Tuple[int, int]]) -> str:
        ex = self.ex
        tgt = ex._cascade_rows()
        return self._start_plan(todo, tgt)

    def _start_plan(self, todo: Sequence[Tuple[int, int]], tgt: Any) -> str:
        ex = self.ex
        items: List[Tuple[int, int, int]] = []
        res: Dict[int, Set[int]] = {}
        by_l: Dict[int, List[int]] = {}
        for l, e in todo:
            by_l.setdefault(int(l), []).append(int(e))
        free_of: Dict[int, List[int]] = {}
        for l in by_l:
            tier_row, _slot_row, cpu_row_row = ex._rows(l)
            _ref, _standby, free = ex._standby_of(l, tier_row, cpu_row_row)
            busy = tgt.get(int(l))
            if busy:
                free = [r for r in free if int(r) not in busy]
            free_of[l] = free
        for l, e in todo:  # coldest first across layers
            fr = free_of.get(int(l))
            if not fr:
                self.counters["short"] += 1  # no free CPU row in this layer: a grow converts it (or KV-AHEAD) as before
                continue
            r = int(fr.pop(0))
            items.append((int(l), int(e), r))
            res.setdefault(int(l), set()).add(r)
        if not items:
            return "short"
        return self._start_items(items, res)

    def _start_items(self, items: List[Tuple[int, int, int]], res: Dict[int, Set[int]]) -> str:
        """The job's start on a planned item list (expert -> its reserved free row): stale claims on the rows go, the rows are reserved,
        the copy job starts. Shared by the in-path ``_start`` and the side scan's ``scan_apply``."""
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        claims = 0
        for l, _e, r in items:
            # the row's bytes are replaced: a stale claim on it goes NOW (formhp-seqscale2-1028, as KV-AHEAD's start)
            if ex.holder[l].pop(int(r), None) is not None:
                claims += 1
        self.counters["claim_dropped"] += claims
        with self._lock:  # formhp-rcsnap-1102: the rows are reserved BEFORE the thread starts; walks see whole dicts
            self.reserved = res
        job: Dict[str, Any] = {"items": items, "lanes": _split_lanes(items, lanes_n()), "done": [], "written": [],
                               "stop": threading.Event(), "finished": threading.Event(), "error": None,
                               "t0": time.perf_counter(), "ms": 0.0, "bytes": 0, "lock": threading.Lock(),
                               # formhp-roundside-B2-1105: the side job and the round path never adopt the same items (non-blocking on the round side)
                               "side_lock": threading.Lock(), "side_res": {},
                               "readers": KE.row_readers(getattr(ex, "forward_stream", None))}
        self.job = job
        self.counters["jobs"] += 1
        if self.background:
            # formhp-h3-1105 (FORMHP-SCHED-THREAD): the persistent coordinator takes the job -- no Thread.start() (bootstrap + GIL
            # hand-over) on the scheduler thread; the handle joins like the thread did
            from flliper.srt import formhp_sched_thread as _st

            job["thread"] = _st.start("formhp-room-copy", self._run, (job,))
        else:
            self._run(job)
        return "started"

    # -- formhp-roundside-B4-1105: the band scan + row plan as a side job --------------------------------------------------------
    def scan_snapshot(self, sig: Tuple[int, ...]) -> Optional[Dict[str, Any]]:
        """Round boundary: the inputs of ``_scan`` + ``_start``'s row plan, copied now (heat -- its decay runs on this thread --, the map
        rows, holders, open write windows, the cascade's / KV-AHEAD's rows, quarantine, the level). None = nothing to plan (no band)."""
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        t0 = time.perf_counter()
        k = self._k_lend()
        self.counters["scans"] += 1
        self.k_lend = k
        if k is None or k >= int(ex.k):
            with self._lock:
                bs: Dict[int, Set[int]] = {}
                self.band, self.band_set, self.keep_set, bs = {}, bs, bs, bs
                self.band_n = self.covered = 0
            return None
        heat = np.asarray(ex.heat())
        ahead = getattr(ex, "_ahead_job", None)
        layers = []
        for l in range(int(ex.L)):
            tier_row, _slot_row, cpu_row_row = ex._rows(l)
            KE.row_holders(tier_row, cpu_row_row, ex.holder[l])  # the live refresh ``_scan`` makes (vectorised), then the copy
            layers.append({"l": l, "tier": np.array(tier_row, copy=True), "cpu": np.array(cpu_row_row, copy=True),
                           "holder": dict(ex.holder[l]), "n_rows": int(ex._n_rows(l)), "rows_k": int(ex.arena.rows_of(l, int(k))),
                           "odd": KE._open_rows(ex.store, l), "resv": set(getattr(ex, "_ahead_reserved", {}).get(l, ()))})
        return {"sig": tuple(sig), "k": int(k), "ex_k": int(ex.k), "heat": heat, "layers": layers,
                "quar": dict(getattr(ex, "quarantine", None) or {}), "tgt": {int(l): (v if isinstance(v, frozenset) else set(v))   # review 1107: frozen pinned rows are shared
                                                                      for l, v in (ex._cascade_rows() or {}).items()},
                "in_ahead": {(int(it[0]), int(it[1])) for it in (ahead["items"] if ahead is not None else ())},
                "snap_ms": (time.perf_counter() - t0) * 1e3}

    def scan_compute(self, snap: Dict[str, Any]) -> Dict[str, Any]:
        """Side thread (pure on the snapshot, plus the store index's quarantine peek): the band, its keep set, the experts without a copy
        (coldest first) and their reserved free rows -- exactly ``_scan`` + ``_start``'s plan on these inputs."""
        from flliper.srt import formhp_kv_elastic as KE

        heat = snap["heat"]
        k = int(snap["k"])
        peek = getattr(self.source, "peek_scales", None)
        released = []
        quar = dict(snap["quar"])
        for key in list(quar):
            sc = peek(int(key[0]), int(key[1])) if callable(peek) else None
            if sc is not None and all(math.isfinite(float(x)) for x in sc):
                quar.pop(key, None)
                released.append(key)
        band: Dict[int, List[int]] = {}
        keep: Dict[int, Set[int]] = {}
        todo: List[Tuple[int, int, int]] = []
        n_all = cov = 0
        lay = {int(L_["l"]): L_ for L_ in snap["layers"]}
        for l, L_ in lay.items():
            tier_row, cpu_row_row = L_["tier"], L_["cpu"]
            host = np.nonzero(np.asarray(tier_row) == KE.TIER_HOST)[0]
            n = int(host.size) - int(L_["rows_k"])
            if n <= 0:
                continue
            h = np.asarray(heat[l], dtype=np.float64)[host]
            order = host[np.lexsort((host, h))].tolist()
            b = [int(e) for e in order[:n]]
            band[l] = b
            keep[l] = set(int(e) for e in order[:min(len(order), int(math.ceil(BAND_MARGIN * n)))])
            hold = L_["holder"]
            KE.row_holders(tier_row, cpu_row_row, hold)
            ref = KE._referenced_rows(tier_row, cpu_row_row)
            tl = np.asarray(tier_row).tolist()
            standby = {e: r for r, e in hold.items() if r not in ref and 0 <= r < int(L_["n_rows"]) and tl[e] == KE.TIER_HOST}
            if L_["odd"]:
                standby = {e: r for e, r in standby.items() if r not in L_["odd"]}
            L_["_ref"], L_["_tl"] = ref, tl
            n_all += len(b)
            for i, e in enumerate(b):
                if e in standby:
                    cov += 1
                elif (l, e) in quar:
                    continue
                elif (l, e) not in snap["in_ahead"]:
                    todo.append((i, l, e))
        todo.sort()
        todo2 = [(l, e) for _i, l, e in todo][:JOB_MAX]
        items: List[Tuple[int, int, int]] = []
        res: Dict[int, Set[int]] = {}
        short = 0
        free_of: Dict[int, List[int]] = {}
        for l, e in todo2:
            if l not in free_of:
                L_ = lay[l]
                ref, tl, hold = L_["_ref"], L_["_tl"], L_["holder"]
                resv = L_["resv"]
                free = [r for r in range(int(L_["n_rows"])) if r not in ref and r not in resv and not (r in hold and tl[hold[r]] == KE.TIER_HOST)]
                busy = snap["tgt"].get(int(l))
                if busy:
                    free = [r for r in free if int(r) not in busy]
                free_of[l] = free
            fr = free_of[l]
            if not fr:
                short += 1
                continue
            r = int(fr.pop(0))
            items.append((int(l), int(e), r))
            res.setdefault(int(l), set()).add(r)
        return {"sig": snap["sig"], "k": k, "band": band, "keep": keep, "n_all": n_all, "cov": cov, "items": items, "res": res,
                "short": short, "released": released, "todo_n": len(todo2)}

    def scan_apply(self, out: Dict[str, Any]) -> str:
        """Round boundary: the side scan's result -- discarded when the signature moved (a commit, k, stage, room) or a job / an edit came
        in between (re-picked at the next due scan); else every planned row is checked once more against the live state (still no reference,
        no live claim of a host expert, not the cascade's / KV-AHEAD's), stale items dropped, the band swapped in and the job started."""
        from flliper.srt import formhp_kv_elastic as KE

        if not self.alive() or self.job is not None or self.edit_pending or tuple(out["sig"]) != self._signature():
            self.counters["scan_discarded"] = self.counters.get("scan_discarded", 0) + 1
            self._next_scan = -1e18  # asked again at the next tick past SCAN_MIN_S
            return "discarded"
        ex = self.ex
        if getattr(ex, "_host_tight", False):
            self._next_scan = -1e18                      # (426) the side scan's plan is not started near the host's floor (pump holds; asked again)
            return "host tight"
        q = getattr(ex, "quarantine", None)
        for key in out["released"]:
            if q is not None and q.pop(key, None) is not None:
                logger.info("%s expert (%d, %d) released from the quarantine: its store entry reads finite scales now", MARK,
                            int(key[0]), int(key[1]))
        bs = {l: set(v) for l, v in out["band"].items()}
        with self._lock:
            self.band, self.band_set, self.keep_set = out["band"], bs, out["keep"]
            self.band_n, self.covered = int(out["n_all"]), int(out["cov"])
        self.counters["short"] += int(out["short"])
        if not out["items"]:
            if self.band_n and not self._ready_said and not out["todo_n"]:
                self._ready_said = True
                self._ready_line()
            return "ready" if not out["todo_n"] else "short"
        self._ready_said = False
        tgt = ex._cascade_rows() or {}
        resv_live = getattr(ex, "_ahead_reserved", {}) or {}
        refs: Dict[int, set] = {}
        items, res = [], {}
        for l, e, r in out["items"]:
            tier_row, _s, cpu_row_row = ex._rows(l)
            ref = refs.get(l)
            if ref is None:
                ref = refs[l] = KE._referenced_rows(tier_row, cpu_row_row)
            h = ex.holder[l].get(int(r))
            if (int(r) in ref or int(r) in (tgt.get(l) or ()) or int(r) in (resv_live.get(l) or ())
                    or (h is not None and int(tier_row[int(h)]) == KE.TIER_HOST) or int(tier_row[int(e)]) != KE.TIER_HOST):
                self.counters["scan_stale_items"] = self.counters.get("scan_stale_items", 0) + 1
                continue
            items.append((int(l), int(e), int(r)))
            res.setdefault(int(l), set()).add(int(r))
        if not items:
            return "short"
        return self._start_items(items, res)

    def _run(self, job: Dict[str, Any]) -> None:
        """Coordinator of one job (formhp-rc2-1104): the thread that was started (or the caller, non-background) asks the kernel for
        every record ONCE (``prefetch``), runs lane 0 itself, runs lanes 1.. on helper threads, JOINS them and then -- alone --
        finishes the job. One finisher, no lane-vs-lane finish race: ``finished`` is set once, behind the last lane, and that is what
        ``stop()`` waits for. The default is ONE lane = this thread alone, the old single-worker picture."""
        from flliper.srt import formhp_kv_elastic as KE

        helpers: List[threading.Thread] = []
        try:
            try:
                from flliper.srt.formhp_bg_pin import pin_background_thread

                pin_background_thread("formhp-room-copy")  # off the CPU tier's hot cpus, nice up
            except Exception:  # noqa: BLE001 -- placement is an optimisation
                pass
            pre = getattr(self.source, "prefetch", None)
            if callable(pre):
                pre(job["items"])  # formhp-pfree-1104 READAHEAD: every record of the job requested at once, ONCE per job
            if not KE.readers_done(job):
                return
            lanes = [ln for ln in job["lanes"] if ln] or [[]]
            for i, subset in enumerate(lanes[1:], 1):
                helpers.append(_lane_start("formhp-room-copy-%d" % i, self._lane, (job, subset, True)))
            self._lane(job, lanes[0], False)
        except BaseException as exc:  # noqa: BLE001 -- named at adoption; the copy goes off, the old form stays
            job["error"] = exc
        finally:
            for th in helpers:
                th.join()
            self._finish_job(job)

    def _lane(self, job: Dict[str, Any], subset: Sequence[Tuple[int, int, int]], pin: bool) -> None:
        """One worker lane: each item's bytes out of host storage into its RESERVED row (rows are disjoint across lanes by the
        reservation in ``_start``), inside the row's write window. The seqlock per row is unchanged. An error in any lane stops
        the others at their next item."""
        try:
            if pin:
                try:
                    from flliper.srt.formhp_bg_pin import pin_background_thread

                    pin_background_thread("formhp-room-copy")
                except Exception:  # noqa: BLE001
                    pass
            store = self.ex.store
            w = getattr(store, "row_writing", None)
            #: formhp-a2-polls-1108: a finished row IS the rpump job's event -- bind the kicker once per lane
            #: (kick_rpump is a no-op when the side job does not run; the room copy then stays as before)
            try:
                from flliper.srt import formhp_side_elastic as _se
            except Exception:  # noqa: BLE001
                _se = None
            got = 0
            try:
                for l, e, r in subset:
                    if job["stop"].is_set() or job["error"] is not None:
                        break
                    row = store.cpu[l][r]
                    with (w(l, r) if callable(w) else contextlib.nullcontext()):
                        job["written"].append((l, r))  # its window is open from here (seqscale2-1028)
                        _prefault_row(row)  # formhp-rc2-1104: INSIDE the window -- the prefault writes bytes
                        sc = self.source.fill(row, l, e)
                    job["done"].append((l, e, r, tuple(float(x) for x in sc)))
                    if _se is not None:
                        _se.kick_rpump()  # formhp-a2-polls-1108: the finished row wakes the adoption job now, not on its old period
                    try:
                        got += int(row.gu.numel()) * int(row.gu.element_size()) + \
                            int(row.down.numel()) * int(row.down.element_size())
                    except Exception:  # noqa: BLE001 -- a fake row in a test
                        pass
            finally:
                if got:
                    with job["lock"]:
                        job["bytes"] += got
        except BaseException as exc:  # noqa: BLE001 -- named at adoption; the copy goes off, the old form stays
            job["error"] = exc

    def _finish_job(self, job: Dict[str, Any]) -> None:
        """The job's end: every lane has ended, so nobody writes a row of it any more, and ``done`` holds the experts that are complete. That is said at once (``finished``): the scheduler thread may stand and wait for it
        (:meth:`stop`). What the source has to put away touches no row and comes behind it -- in front of it a stop waited for the checkpoint's files of every layer, seconds instead of one expert. Its rows stay reserved until
        the scheduler thread has adopted the job. A failure behind the end is named and concerns nobody: the next job begins on a thread of its own."""
        job["t_end"] = time.perf_counter()
        job["ms"] = (job["t_end"] - job["t0"]) * 1e3
        n, asked = len(job["done"]), job.get("t_stop")
        job["finished"].set()
        failed, did = False, ""
        try:
            fl = getattr(self.source, "flush", None)
            did = fl() if callable(fl) else ""
        except Exception as exc:  # noqa: BLE001 -- files only
            failed, did = True, f"FAILED: {type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - job["t_end"]) * 1e3
        if asked is not None or failed or ms >= AWAY_SAID_MS:
            (logger.warning if failed else logger.info)("%s END experts=%d of %d stop_to_end_ms=%s put_away_ms=%.1f (%s)", MARK, n, len(job["items"]), "-" if asked is None else f"{max(0.0, job['t_end'] - asked) * 1e3:.1f}",
                                                        ms, did or "nothing to put away")

    def stop(self) -> Optional[str]:
        """Before the executor edits the map or the arena: the job stops after its current expert and what it finished is
        adopted. Returns why the edit must wait (the expert did not end within AHEAD_JOIN_S) or None. Waited for is the end of the
        copying (:meth:`_finish_job`), not that of the thread, which still puts files away."""
        from flliper.srt import formhp_kv_elastic as KE

        job = self.job
        if job is None:
            return None
        job.setdefault("t_stop", time.perf_counter())
        job["stop"].set()
        if not job["finished"].wait(KE.AHEAD_JOIN_S):
            return f"{KE.AHEAD_REFUSAL} the room RAM copy is finishing an expert"
        self.counters["stopped"] += 1
        self._adopt()
        return None

    def stop_nowait(self) -> Optional[str]:
        """formhp-rcstop2-1102 (review 60 MUST): :meth:`stop` without the join. Sets the job's stop flag; a FINISHED job is adopted
        now (None); one still inside an expert returns why the edit must wait -- the caller (``HostKvElastic.ahead_stop_nowait``:
        ``land`` / ``fill_free`` on the scheduler thread) refuses the edit at this boundary and asks again at the next one."""
        from flliper.srt import formhp_kv_elastic as KE

        job = self.job
        if job is None:
            return None
        job.setdefault("t_stop", time.perf_counter())
        job["stop"].set()
        if not job["finished"].is_set():
            return f"{KE.AHEAD_REFUSAL} the room RAM copy is finishing an expert"
        self.counters["stopped"] += 1
        self._adopt()
        return None

    def coming(self) -> Set[Tuple[int, int]]:
        """(layer, expert) the running job has finished (adopted by the grow's ``ahead_stop``)."""
        job = self.job
        if job is None:
            return set()
        return {(int(d[0]), int(d[1])) for d in list(job["done"])}

    def adopt_done(self) -> int:
        """formhp-roomchg-1105 Hebel 5: the grow's form of ``stop`` -- no stop flag, no join: the running job's finished experts not adopted
        yet are adopted now (scheduler thread), the job keeps copying into its other reserved rows. Returns the experts handled."""
        job = self.job
        if job is None or job["error"] is not None:
            return 0
        return self._adopt_items(job, None)

    def _adopt_items(self, job: Dict[str, Any], max_ms: Optional[float], *, block: bool = False) -> int:
        """Adopt ``job["done"][adopted_i:]`` (all, or until ``max_ms`` passed): each finished row whose expert still sits on the 5090
        without another copy becomes its standby copy (``_adopt_row``: scales, window closed, filled, pinned, door-registered); the
        rest are spare rows or homes hit (named). The job's running totals carry the counts for its end line. Returns the experts
        handled in this call.

        formhp-roundside-B2-1105: the store half of an item may already have run on the side thread (``side_adopt``: its outcome waits in
        ``job["side_res"]``) -- then only the claim half runs here. The side job's lock is taken without waiting (``block`` = wait, only the
        job's end / the blocking stop); a busy side job leaves the items for the next call (0)."""
        lk = job.get("side_lock")
        if lk is not None and not lk.acquire(blocking=bool(block), timeout=(2.0 if block else -1)):
            return 0
        try:
            ex = self.ex
            done = job["done"]
            i0 = int(job.get("adopted_i", 0))
            n = len(done)
            if i0 >= n:
                return 0
            t_end = None if max_ms is None else time.perf_counter() + float(max_ms) / 1e3
            ctx = self._claim_ctx(job)
            side_res = job.get("side_res") or {}
            i = i0
            while i < n:
                l, e, r, sc = done[i]
                out = side_res.pop(i, None)
                if out is None:
                    out = self._adopt_store(l, e, r, sc, ctx["ref_of"])
                i += 1
                self._adopt_claim(job, l, e, r, out, ctx)
                if t_end is not None and time.perf_counter() >= t_end:
                    break
            job["adopted_i"] = i
            self.counters["adopt_slices"] = self.counters.get("adopt_slices", 0) + (1 if max_ms is not None else 0)
            return i - i0
        finally:
            if lk is not None:
                lk.release()
                _kick_rpump_if_backlog(job)  # formhp-a2-review-1108: a side tick that met this lock left without work

    def _claim_ctx(self, job: Dict[str, Any]) -> Dict[str, Any]:
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        refs: Dict[int, set] = {}

        def ref_of(l: int) -> set:
            v = refs.get(l)
            if v is None:
                tier_row, _s, cpu_row_row = ex._rows(l)
                v = refs[l] = KE._referenced_rows(tier_row, cpu_row_row)
            return v

        return {"ref_of": ref_of, "standby_of": {}, "t": float(ex.clock()),
                "adopted_rows": job.setdefault("adopted_rows", {}), "acc": job.setdefault("acc", {"ok": 0, "spare": 0, "homes": 0})}

    def _adopt_store(self, l: int, e: int, r: int, sc: Any, ref_of: Callable[[int], set]) -> Any:
        """The store half of one finished item (any thread): a row the map routes an expert to is never adopted ("home"); else
        ``_adopt_row`` (scales, window closed, filled, pinned, door-registered) -> "ok", or the store's non-finite refusal (the exception,
        handled by the claim half). Any other exception propagates."""
        from flliper.srt import formhp_kv_elastic as KE

        if int(r) in ref_of(l):
            return "home"
        try:
            KE._adopt_row(self.ex.store, l, r, sc)
        except Exception as exc:  # noqa: BLE001 - formhp-nanscale-1102: non-finite scales (the store's gate)
            if type(exc).__name__ != "FormhpControlError":
                raise
            return exc
        return "ok"

    def _adopt_claim(self, job: Dict[str, Any], l: int, e: int, r: int, out: Any, ctx: Dict[str, Any]) -> None:
        """The claim half of one item (scheduler thread / round boundary): the holder claim, the row's use stamp, or spare / home / the
        non-finite refusal named -- exactly the old per-item bookkeeping."""
        from flliper.srt import formhp_kv_elastic as KE

        ex = self.ex
        acc = ctx["acc"]
        ctx["adopted_rows"].setdefault(int(l), set()).add(int(r))  # handled: no longer a row being written (busy_rows)
        if isinstance(out, str) and out == "home":
            acc["homes"] += 1
            logger.error("%s wrote CPU row %d of layer %d, which the map now routes an expert to -- not adopted, its "
                         "window stays open (the fill refuses it); a row reservation was bypassed", MARK, int(r), int(l))
            return
        h = ex.holder[l].get(int(r))
        if h is not None and int(h) != int(e):
            ex.holder[l].pop(int(r), None)  # a claim set meanwhile names bytes this row no longer holds
            self.counters["claim_dropped"] += 1
        if isinstance(out, BaseException):
            self.counters["nonfinite"] = self.counters.get("nonfinite", 0) + 1
            ex.note_unadopted(l, r, e, out, "room-copy")  # row released, expert quarantined, named once
            return
        ex._row_seen[(int(l), int(r))] = ctx["t"]
        tier_row, _slot_row, cpu_row_row = ex._rows(l)
        sb = ctx["standby_of"].get(l)
        if sb is None:
            sb = ctx["standby_of"][l] = ex._standby_of(l, tier_row, cpu_row_row, need_free=False)[1]
        other = sb.get(int(e))
        if int(tier_row[int(e)]) == KE.TIER_HOST and (other is None or int(other) == int(r)):
            ex.holder[l][int(r)] = int(e)
            sb[int(e)] = int(r)
            acc["ok"] += 1
            self.counters["rows"] += 1
        else:
            acc["spare"] += 1  # the expert left the 5090 / got a copy meanwhile: a complete unclaimed row (released later)
            self.counters["spare"] += 1

    # -- formhp-roundside-B2-1105: the side job ---------------------------------------------------------------------------------
    def side_adopt(self, max_ms: float = 5.0) -> Optional[Dict[str, Any]]:
        """Side thread: the store half (``_adopt_row``) of the running / finished job's next finished items, up to ``max_ms``. Its outcomes
        wait in ``job["side_res"]`` (index -> outcome); the round boundary runs the claim half (``side_apply``). Returns the job and the
        count, None when there is nothing to do or the round path holds the job's lock (it adopts itself then)."""
        job = self.job
        if job is None or job.get("error") is not None:
            return None
        lk = job.get("side_lock")
        if lk is None or not lk.acquire(blocking=False):
            return None
        try:
            done = job["done"]
            res = job["side_res"]
            i = max(int(job.get("adopted_i", 0)), int(job.get("side_claim", 0)))
            n = len(done)
            if i >= n:
                return None
            from flliper.srt import formhp_kv_elastic as KE

            ex = self.ex
            refs: Dict[int, set] = {}

            def ref_of(l: int) -> set:  # the live map, read here (a reserved row never becomes a home: the cascade avoids claimed rows)
                v = refs.get(l)
                if v is None:
                    tier_row, _s, cpu_row_row = ex._rows(l)
                    v = refs[l] = KE._referenced_rows(np.array(tier_row, copy=True), np.array(cpu_row_row, copy=True))
                return v

            t0 = time.perf_counter()
            i0 = i
            while i < n:
                l, e, r, sc = done[i]
                res[i] = self._adopt_store(l, e, r, sc, ref_of)
                i += 1
                if time.perf_counter() - t0 >= float(max_ms) / 1e3:
                    break
            job["side_claim"] = i
            self.counters["side_adopted"] = self.counters.get("side_adopted", 0) + (i - i0)
            self.counters["side_ms"] = float(self.counters.get("side_ms", 0.0)) + (time.perf_counter() - t0) * 1e3
            return {"job": job, "n": i - i0}
        finally:
            lk.release()

    def side_apply(self, out: Optional[Dict[str, Any]]) -> int:
        """Round boundary: the claim half of what the side job adopted in the store (dict pops + holder claims, no device call); a job that
        ended meanwhile was finished by the round path itself (its ``_adopt`` consumed ``side_res``). Returns the items claimed."""
        if not out or out.get("job") is not self.job:
            return 0
        job = out["job"]
        lk = job.get("side_lock")
        if lk is None or not lk.acquire(blocking=False):
            return 0  # the side job is inside its next batch: its results are claimed at the next boundary
        try:
            res = job["side_res"]
            i = int(job.get("adopted_i", 0))
            end = int(job.get("side_claim", i))
            if end <= i:
                return 0
            ctx = self._claim_ctx(job)
            done = job["done"]
            j = i
            while j < end:
                out_j = res.pop(j, None)
                l, e, r, sc = done[j]
                if out_j is None:
                    out_j = self._adopt_store(l, e, r, sc, ctx["ref_of"])
                self._adopt_claim(job, l, e, r, out_j, ctx)
                j += 1
            job["adopted_i"] = j
            self.counters["side_claimed"] = self.counters.get("side_claimed", 0) + (j - i)
            return j - i
        finally:
            lk.release()
            _kick_rpump_if_backlog(job)  # formhp-a2-review-1108: a side tick that met this lock left without work

    def _adopt(self) -> None:
        ex = self.ex
        job, self.job = self.job, None
        if job is None:
            with self._lock:
                self.reserved = {}
            return
        done = list(job["done"])
        finished = {(int(l), int(r)) for l, _e, r, _sc in done}
        t = float(ex.clock())
        if job["error"] is None:
            self._adopt_items(job, None, block=True)  # the rest the round-edge slices / the side job did not adopt yet
        with self._lock:
            self.reserved = {}
        acc = job.get("acc") or {"ok": 0, "spare": 0, "homes": 0}
        ok, spare, homes = int(acc["ok"]), int(acc["spare"]), int(acc["homes"])
        # rows written but not finished (stop mid-expert, an error): no claim may stay on them, their windows stay open
        unfinished = 0
        for l, r in sorted(set(job["written"]) - finished if job["error"] is None else set(job["written"])):
            if ex.holder[l].pop(int(r), None) is not None:
                self.counters["claim_dropped"] += 1
            unfinished += 1
        self.counters["unfinished"] += unfinished
        self.counters["home_hit"] += homes
        if job["error"] is not None:
            err = job["error"]
            self.broken = f"{type(err).__name__}: {err}"[:240]
            logger.error("%s OFF for this boot (%s): victims without a copy are copied down / converted on the card as before",
                         MARK, self.broken)
            return
        note_rate(len(done), float(job["ms"]))
        st = getattr(self.source, "stats", {}) or {}
        a = self._acc
        a["rows"] += ok
        a["ms"] += float(job["ms"])
        a["bytes"] += int(job["bytes"])
        a["jobs"] += 1
        if t - self._line_t >= LINE_EVERY_S:
            self._line_t = t
            rate, src = ms_per_expert()
            logger.info("%s copy rows=%d jobs=%d mib=%.1f ms=%.1f gbps=%.2f ms_per_expert=%.2f(%s) band=%d covered=%d k_lend=%s "
                        "spare=%d unfinished=%d short=%d src_store=%d src_ckpt=%d crc_bad=%d store_written=%d%s (lend band "
                        "copied from host storage beside the rounds: no card, no D2H; FLLIPER_FORMHP_ROOM_RAM_COPY)", MARK,
                        a["rows"], a["jobs"], a["bytes"] / 2**20, a["ms"],
                        a["bytes"] / max(a["ms"] * 1e-3, 1e-9) / 1e9, rate, src, self.band_n, self.covered + ok,
                        self.k_lend, self.counters["spare"], self.counters["unfinished"], self.counters["short"],
                        int(st.get("store", 0)), int(st.get("ckpt", 0)), int(st.get("crc_bad", 0)),
                        int(st.get("written", 0)),
                        f" store_write_skip=({st['write_skip']})" if st.get("write_skip") else "")
            crc_now = int(st.get("crc_bad", 0))
            bw_note(a["bytes"] / max(a["ms"] * 1e-3, 1e-9) / 1e9, max(0, crc_now - self._crc_noted),
                    len([ln for ln in (job.get("lanes") or [1]) if ln]) or 1)
            self._crc_noted = crc_now
            self._acc = {"rows": 0, "store": 0, "ckpt": 0, "ms": 0.0, "bytes": 0, "jobs": 0}

    def _ready_line(self) -> None:
        ex = self.ex
        try:
            per = float(ex.arena.mapped(int(ex.arena.slots_boot))) / max(1, int(ex.arena.slots_boot) * int(ex.L))
        except Exception:  # noqa: BLE001
            per = 0.0
        st = getattr(ex, "store", None)
        pin = getattr(st, "reserve_pin", None) or {}
        logger.info("%s ready band=%d covered=%d k_lend=%s k=%d target_mib=%d band_gib=%.2f pinned_reserve_gib=%.2f "
                    "pin_failed=%d (every expert a chunk room of the lend ceiling would demote keeps a CPU copy: a lend is a "
                    "tier flip, no D2H; host RAM named, never a refusal)", MARK, self.band_n, self.covered,
                    self.k_lend, int(ex.k), self.target_bytes() // 2**20, self.band_n * per / 2**30,
                    float(pin.get("bytes", 0)) / 2**30, int(pin.get("failed", 0)))


# ---------------------------------------------------------------------------------------------------------------------
# wiring + the host-RAM ledger's post
# ---------------------------------------------------------------------------------------------------------------------
def build_for_host(ex: Any, model_dir: Optional[str]) -> Optional[RoomRamCopy]:
    """The host executor's copy (None, named, when switched off or no host storage source exists)."""
    if not room_ram_copy_on():
        from flliper.srt.layers.moe.formhp_swap_cascade import set_audit_source

        set_audit_source(None, "FLLIPER_FORMHP_ROOM_RAM_COPY=0, so nobody opens the experts' host storage")
        logger.info("%s OFF (FLLIPER_FORMHP_ROOM_RAM_COPY=0): a room's victims get copies only from the KV-AHEAD copy-down, the "
                    "rest is converted on the card", MARK)
        return None
    store = ckpt = None
    why_store = why_ckpt = ""
    try:
        L, E = (int(x) for x in np.asarray(ex.mirror.tier_of).shape)
        from flliper.srt.layers.moe.formhp_cpu_store import store_from_env

        store, why_store = store_from_env(model_dir or "", L, E)
    except Exception as exc:  # noqa: BLE001
        store, why_store = None, f"{type(exc).__name__}: {exc}"
    if model_dir:
        try:
            from flliper.srt.layers.moe.formhp_cpu_store import ThreadShardSource

            ckpt = ThreadShardSource(model_dir)
        except Exception as exc:  # noqa: BLE001
            ckpt, why_ckpt = None, f"{type(exc).__name__}: {exc}"
    else:
        why_ckpt = "no model dir"
    if store is None and ckpt is None:
        logger.warning("%s OFF: no host storage source (store: %s; checkpoint: %s) -- the old form stays", MARK, why_store,
                       why_ckpt)
        return None
    rc = RoomRamCopy(ex, RowSource(store, ckpt))
    try:  # formhp-e1fix-1103 F4: a live-corrupt expert's rescue reads host storage through its OWN source (own fds, no write-through)
        from flliper.srt.layers.moe.formhp_swap_cascade import set_rescue_source

        set_rescue_source(RowSource(store, ckpt, write_through=False))
        # formhp-e1fix-1103 N2: the live-slot audit / the diagnosis' store check: store records only, own fds. Without a store the audit takes the checkpoint's experts, repacked as the store's are; that a
        # live slot of a card comes back to these very bytes is seen for NVFP4 only, and a format that rounds on the way would have every expert named
        from flliper.srt.layers.moe.formhp_swap_cascade import set_audit_source

        fmt = str(getattr(_ef_cur(), "name", ""))
        from flliper.srt.layers.moe.formhp_live_audit import FILE_FORMS, FileRows

        if fmt in FILE_FORMS and model_dir:                      # (rows that are the checkpoint's bytes: nothing to repack)
            set_audit_source(FileRows(model_dir))
        elif store is not None or fmt == "nvfp4":
            set_audit_source(RowSource(store, None if store is not None else ckpt, write_through=False))
        else:
            set_audit_source(None, f"no packed copy of the experts on disk ({why_store}), and experts of format {fmt or '?'} are not held against the checkpoint")
    except Exception as exc:  # noqa: BLE001 -- the rescue is then off by name at its use
        logger.warning("%s: live-corrupt rescue source not registered: %s", MARK, exc)
    logger.info("%s ON: source store=%s checkpoint=%s target_mib=%d (0 MiB set = the chunk room's lend ceiling) "
                "band_margin=%.2f job_max=%d", MARK, getattr(store, "dir", None) or f"none ({why_store})",
                "yes" if ckpt is not None else f"none ({why_ckpt})", rc.target_bytes() // 2**20, BAND_MARGIN, JOB_MAX)
    return rc


def ledger_gib(host_copies_gib: float) -> float:
    """formhp-lendcopy2-1030: the host-RAM ledger's STANDING post of the band copies (out of the elastic ``host_copies``
    bound): FLLIPER_FORMHP_ROOM_RAM_COPY_MIB when set, else the chunk room's lend ceiling share (FLLIPER_FORMHP_ROOM_LEND_PCT,
    default 85 %) of the host copies; 0 when switched off. Named, never a refusal."""
    if not room_ram_copy_on() or host_copies_gib <= 0:
        return 0.0
    mib = band_mib_env()
    if mib > 0:
        return min(float(host_copies_gib), mib / 1024.0)
    try:
        from flliper.srt.environ import envs

        pct = float(envs.FLLIPER_FORMHP_ROOM_LEND_PCT.get())
    except Exception:  # noqa: BLE001
        try:
            pct = float(os.environ.get("FLLIPER_FORMHP_ROOM_LEND_PCT", "85") or 85.0)
        except ValueError:
            pct = 85.0
    return float(host_copies_gib) * max(0.0, min(100.0, pct)) / 100.0


__all__ = ["MARK", "RoomRamCopy", "RowSource", "build_for_host", "ledger_gib", "room_ram_copy_on", "band_mib_env",
           "ms_per_expert", "note_rate", "reset_rate"]


# §39: the zc owner / staged fills of these row loops are fenced once per call (formhp_zc.batched), not per element
from flliper.srt.layers.moe import formhp_zc as _zc_b39  # noqa: E402

RoomRamCopy._adopt_items = _zc_b39.batched(RoomRamCopy._adopt_items)
RoomRamCopy.side_adopt = _zc_b39.batched(RoomRamCopy.side_adopt)
RoomRamCopy.side_apply = _zc_b39.batched(RoomRamCopy.side_apply)
